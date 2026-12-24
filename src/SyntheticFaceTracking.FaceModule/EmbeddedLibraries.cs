using System.Reflection;
using System.Runtime.Loader;

namespace SyntheticFaceTracking.FaceModule;

internal static class EmbeddedLibraries
{
    public static void LoadAudio()
    {
        Assembly plugin = typeof(EmbeddedLibraries).Assembly;
        AssemblyLoadContext context = AssemblyLoadContext.GetLoadContext(plugin) ?? AssemblyLoadContext.Default;
        Load(plugin, context, "NAudio.Core");
        Load(plugin, context, "NAudio.Wasapi");
    }

    private static void Load(Assembly plugin, AssemblyLoadContext context, string name)
    {
        if (context.Assemblies.Any(item => string.Equals(item.GetName().Name, name, StringComparison.Ordinal)))
        {
            return;
        }

        using Stream library = plugin.GetManifestResourceStream($"{name}.dll")
            ?? throw new InvalidOperationException($"this build is missing {name}.dll");
        _ = context.LoadFromStream(library);
    }
}
