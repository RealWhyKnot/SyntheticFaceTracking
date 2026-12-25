using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace SyntheticFaceTracking.Updater;

internal sealed class ReleaseClient : IDisposable
{
    public static readonly Uri DefaultReleasesUri = new(
        $"https://api.github.com/repos/{ReleaseSelector.RepositorySlug}/releases?per_page=30");

    private const int MaxApiResponseBytes = 2 * 1024 * 1024;
    private readonly HttpClient _http;
    private readonly Uri _releasesUri;
    private readonly bool _ownsClient;

    public ReleaseClient(string userAgentVersion)
        : this(CreateHttpClient(userAgentVersion), DefaultReleasesUri, ownsClient: true)
    {
    }

    internal ReleaseClient(HttpClient httpClient, Uri releasesUri, bool ownsClient = false)
    {
        _http = httpClient;
        _releasesUri = releasesUri;
        _ownsClient = ownsClient;
    }

    public async Task<IReadOnlyList<GithubRelease>> FetchReleasesAsync(CancellationToken cancellationToken)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, _releasesUri);
        request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/vnd.github+json"));
        request.Headers.Add("X-GitHub-Api-Version", "2022-11-28");

        using HttpResponseMessage response = await _http.SendAsync(
            request,
            HttpCompletionOption.ResponseHeadersRead,
            cancellationToken);
        EnsureSuccessOrDescribe(response, "check GitHub Releases");

        byte[] payload = await ReadBoundedBytesAsync(response, MaxApiResponseBytes, "GitHub release response", cancellationToken);
        List<GithubRelease>? releases = JsonSerializer.Deserialize(payload, UpdaterJsonContext.Default.ListGithubRelease);
        return releases ?? [];
    }

    public async Task<(string PackagePath, IntegrityManifest Manifest)> DownloadVerifiedPackageAsync(
        UpdatePlan plan,
        string stagingDirectory,
        Action<long, long>? onProgress,
        CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(stagingDirectory))
        {
            throw new InvalidOperationException("Staging directory is not set.");
        }

        Directory.CreateDirectory(stagingDirectory);
        CleanStaleStagingFiles(stagingDirectory);

        string manifestText = await DownloadManifestTextAsync(plan.IntegrityDownloadUrl, cancellationToken);
        var manifest = IntegrityManifest.Parse(manifestText, plan.PackageAssetName);

        string finalPath = Path.Combine(stagingDirectory, plan.PackageAssetName);
        string tempPath = Path.Combine(stagingDirectory, $"{plan.PackageAssetName}.{Guid.NewGuid():N}.tmp");

        try
        {
            await DownloadVerifiedFileAsync(
                plan.PackageDownloadUrl,
                tempPath,
                manifest.Archive,
                onProgress,
                cancellationToken);
            File.Move(tempPath, finalPath, overwrite: true);
            return (finalPath, manifest);
        }
        finally
        {
            InstallStateReader.DeleteTempFileIfPresent(tempPath);
        }
    }

    private static void CleanStaleStagingFiles(string stagingDirectory)
    {
        foreach (string file in Directory.GetFiles(stagingDirectory))
        {
            InstallStateReader.DeleteTempFileIfPresent(file);
        }
    }

    public void Dispose()
    {
        if (_ownsClient)
        {
            _http.Dispose();
        }
    }

    private async Task<string> DownloadManifestTextAsync(Uri url, CancellationToken cancellationToken)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, url);
        using HttpResponseMessage response = await _http.SendAsync(
            request,
            HttpCompletionOption.ResponseHeadersRead,
            cancellationToken);
        EnsureHttpsResponse(response);
        EnsureSuccessOrDescribe(response, "download the checksum manifest");
        byte[] bytes = await ReadBoundedBytesAsync(
            response,
            IntegrityManifest.MaxManifestBytes,
            "checksum manifest",
            cancellationToken);
        return Encoding.UTF8.GetString(bytes);
    }

    private async Task DownloadVerifiedFileAsync(
        Uri url,
        string tempPath,
        IntegrityEntry expected,
        Action<long, long>? onProgress,
        CancellationToken cancellationToken)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, url);
        using HttpResponseMessage response = await _http.SendAsync(
            request,
            HttpCompletionOption.ResponseHeadersRead,
            cancellationToken);
        EnsureHttpsResponse(response);
        EnsureSuccessOrDescribe(response, $"download {expected.RelativePath}");

        if (response.Content.Headers.ContentLength is long contentLength && contentLength != expected.Size)
        {
            throw new InvalidDataException(
                $"{expected.RelativePath} reports {contentLength} bytes, expected {expected.Size}.");
        }

        long totalRead = 0;
        byte[] buffer = new byte[65536];
        using var hasher = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);

        await using (Stream remote = await response.Content.ReadAsStreamAsync(cancellationToken))
        await using (FileStream local = new(tempPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, 65536, useAsync: true))
        {
            while (true)
            {
                int read = await remote.ReadAsync(buffer, cancellationToken);
                if (read == 0)
                {
                    break;
                }

                totalRead += read;
                if (totalRead > expected.Size)
                {
                    throw new InvalidDataException(
                        $"{expected.RelativePath} exceeded expected size of {expected.Size} bytes.");
                }

                hasher.AppendData(buffer, 0, read);
                await local.WriteAsync(buffer.AsMemory(0, read), cancellationToken);
                onProgress?.Invoke(totalRead, expected.Size);
            }
        }

        if (totalRead != expected.Size)
        {
            throw new InvalidDataException(
                $"{expected.RelativePath} downloaded {totalRead} bytes, expected {expected.Size}.");
        }

        string actualHash = Convert.ToHexStringLower(hasher.GetHashAndReset());
        if (!string.Equals(actualHash, expected.Sha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException(
                $"SHA-256 mismatch for {expected.RelativePath}: got {actualHash}, expected {expected.Sha256}.");
        }
    }

    private static async Task<byte[]> ReadBoundedBytesAsync(
        HttpResponseMessage response,
        int maxBytes,
        string label,
        CancellationToken cancellationToken)
    {
        if (response.Content.Headers.ContentLength is long declared && declared > maxBytes)
        {
            throw new InvalidDataException($"The {label} exceeded the {maxBytes} byte limit.");
        }

        await using Stream stream = await response.Content.ReadAsStreamAsync(cancellationToken);
        using var output = new MemoryStream();
        byte[] buffer = new byte[16384];
        while (true)
        {
            int read = await stream.ReadAsync(buffer, cancellationToken);
            if (read == 0)
            {
                break;
            }

            if (output.Length + read > maxBytes)
            {
                throw new InvalidDataException($"The {label} exceeded the {maxBytes} byte limit.");
            }

            await output.WriteAsync(buffer.AsMemory(0, read), cancellationToken);
        }

        return output.ToArray();
    }

    private static void EnsureHttpsResponse(HttpResponseMessage response)
    {
        Uri? finalUri = response.RequestMessage?.RequestUri;
        if (finalUri is not null
            && !string.Equals(finalUri.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException("Refusing non-HTTPS redirect during download.");
        }
    }

    private static void EnsureSuccessOrDescribe(HttpResponseMessage response, string action)
    {
        if (response.IsSuccessStatusCode)
        {
            return;
        }

        if (response.StatusCode is HttpStatusCode.Forbidden or HttpStatusCode.TooManyRequests)
        {
            if (response.Headers.TryGetValues("X-RateLimit-Remaining", out IEnumerable<string>? values)
                && values.Any(remaining => string.Equals(remaining, "0", StringComparison.Ordinal)))
            {
                throw new HttpRequestException(
                    "GitHub rate-limited update checks for this connection. Try again in a few minutes.",
                    inner: null,
                    response.StatusCode);
            }
        }

        throw new HttpRequestException(
            string.Create(CultureInfo.InvariantCulture, $"Could not {action} (HTTP {(int)response.StatusCode})."),
            inner: null,
            response.StatusCode);
    }

    private static HttpClient CreateHttpClient(string userAgentVersion)
    {
        SocketsHttpHandler? handler = new()
        {
            AllowAutoRedirect = true,
            MaxAutomaticRedirections = 5,
            ConnectTimeout = TimeSpan.FromSeconds(15),
            PooledConnectionLifetime = TimeSpan.FromMinutes(2),
            AutomaticDecompression = DecompressionMethods.GZip | DecompressionMethods.Deflate,
        };
        try
        {
            var client = new HttpClient(handler, disposeHandler: true)
            {
                Timeout = TimeSpan.FromMinutes(5),
            };
            handler = null;
            string safeVersion = string.IsNullOrWhiteSpace(userAgentVersion) ? "0.0.0" : userAgentVersion;
            client.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("SyntheticFaceTracking-Updater", safeVersion));
            return client;
        }
        finally
        {
            handler?.Dispose();
        }
    }
}
