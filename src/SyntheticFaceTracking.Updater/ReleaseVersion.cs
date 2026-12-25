using System.Globalization;

namespace SyntheticFaceTracking.Updater;

internal readonly record struct ReleaseVersion(int Major, int Minor, int Build, int Revision, bool IsBeta)
    : IComparable<ReleaseVersion>
{
    public string NumericText =>
        string.Create(CultureInfo.InvariantCulture, $"{Major}.{Minor}.{Build}.{Revision}");

    public string DisplayText => IsBeta ? $"{NumericText}-beta" : NumericText;

    public string TagText => $"v{DisplayText}";

    public int CompareTo(ReleaseVersion other)
    {
        int compare = Major.CompareTo(other.Major);
        if (compare != 0)
        {
            return compare;
        }

        compare = Minor.CompareTo(other.Minor);
        if (compare != 0)
        {
            return compare;
        }

        compare = Build.CompareTo(other.Build);
        if (compare != 0)
        {
            return compare;
        }

        compare = Revision.CompareTo(other.Revision);
        return compare != 0 ? compare : IsBeta == other.IsBeta ? 0 : IsBeta ? -1 : 1;
    }

    public static bool operator <(ReleaseVersion left, ReleaseVersion right)
    {
        return left.CompareTo(right) < 0;
    }

    public static bool operator <=(ReleaseVersion left, ReleaseVersion right)
    {
        return left.CompareTo(right) <= 0;
    }

    public static bool operator >(ReleaseVersion left, ReleaseVersion right)
    {
        return left.CompareTo(right) > 0;
    }

    public static bool operator >=(ReleaseVersion left, ReleaseVersion right)
    {
        return left.CompareTo(right) >= 0;
    }

    public static bool TryParse(string? text, out ReleaseVersion version)
    {
        version = default;
        if (string.IsNullOrWhiteSpace(text))
        {
            return false;
        }

        ReadOnlySpan<char> span = text.AsSpan().Trim();
        if (span.Length > 0 && (span[0] == 'v' || span[0] == 'V'))
        {
            span = span[1..];
        }

        bool isBeta = false;
        int dash = span.IndexOf('-');
        if (dash >= 0)
        {
            if (!span[(dash + 1)..].Equals("beta", StringComparison.OrdinalIgnoreCase))
            {
                return false;
            }

            isBeta = true;
            span = span[..dash];
        }

        Span<int> parts = stackalloc int[4];
        if (!TryParseNumericParts(span, parts, out int count))
        {
            return false;
        }

        version = new ReleaseVersion(parts[0], parts[1], parts[2], count == 4 ? parts[3] : 0, isBeta);
        return true;
    }

    public bool MatchesNumeric(ReleaseVersion other) =>
        Major == other.Major && Minor == other.Minor && Build == other.Build && Revision == other.Revision;

    private static bool TryParseNumericParts(ReadOnlySpan<char> span, Span<int> parts, out int count)
    {
        count = 0;
        while (!span.IsEmpty)
        {
            if (count == 4)
            {
                return false;
            }

            int dot = span.IndexOf('.');
            ReadOnlySpan<char> token = dot >= 0 ? span[..dot] : span;
            if (token.IsEmpty
                || !IsAsciiDigits(token)
                || (token.Length > 1 && token[0] == '0')
                || !int.TryParse(token, NumberStyles.None, CultureInfo.InvariantCulture, out int part))
            {
                return false;
            }

            parts[count++] = part;
            if (dot < 0)
            {
                return count >= 3;
            }

            span = span[(dot + 1)..];
            if (span.IsEmpty)
            {
                return false;
            }
        }

        return count >= 3;
    }

    private static bool IsAsciiDigits(ReadOnlySpan<char> value)
    {
        foreach (char character in value)
        {
            if (character is < '0' or > '9')
            {
                return false;
            }
        }

        return true;
    }
}
