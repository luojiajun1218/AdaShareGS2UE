using UnrealBuildTool;

public class AdaShareGSPlayer : ModuleRules
{
    public AdaShareGSPlayer(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine", "NanoGS" });
        PrivateDependencyModuleNames.Add("Json");
        AddEngineThirdPartyPrivateStaticDependencies(Target, "zlib");
    }
}
