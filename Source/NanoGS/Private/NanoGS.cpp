// Copyright OpenSplat4D 2026 All Rights Reserved.
// Copyright Epic Games, Inc. All Rights Reserved.

#include "NanoGS.h"
#include "GaussianSplatViewExtension.h"
#include "NanoGSGaussianSplatRenderer.h"
#include "GaussianSplatSceneProxy.h"
#include "GaussianGlobalAccumulator.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "ShaderCore.h"
#include "SceneViewExtension.h"
#include "Misc/CoreDelegates.h"
#include "Engine/Engine.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "SceneView.h"
#include "StereoRendering.h"
#include "ScreenPass.h"
#include "Misc/EngineVersionComparison.h"
#include "Misc/App.h"
#include "Misc/MessageDialog.h"
#include "Framework/Application/SlateApplication.h"
#include "Internationalization/Internationalization.h"
#include "Internationalization/Culture.h"
#include "RHIFeatureLevel.h"
#include "DynamicRHI.h"

#define LOCTEXT_NAMESPACE "FNanoGSModule"

static TAutoConsoleVariable<int32> CVarCompactVisible(
	TEXT("gs.CompactVisible"), 1,
	TEXT("Stably compact culled splats out of dynamic sort/draw lists. 0 restores the full-list path."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarIntermediateFormat(
	TEXT("gs.IntermediateFormat"), 1,
	TEXT("Intermediate sRGB blending RT format: 0 = PF_FloatRGBA (64-bit), 1 = PF_B8G8R8A8 (32-bit, half ROP/VRAM bandwidth, default)."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarWriteStencil(
	TEXT("gs.WriteStencil"), -1,
	TEXT("Write TSR/TAA responsive AA stencil bit during splat pass: -1 = auto (only when TAA/TSR active, preserves Hi-Z under FXAA/None), 0 = off, 1 = on."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarStereoShareSort(
	TEXT("gs.StereoShareSort"), 0,
	TEXT("In VR stereo rendering (only when gs.CompactVisible=0), reuse the left eye's sorted splat order for the right eye. Default 0 for full asymmetric-FOV stereo without peripheral clipping."),
	ECVF_RenderThreadSafe);

bool ShouldWriteGaussianSplatStencil()
{
	const int32 Mode = CVarWriteStencil.GetValueOnRenderThread();
	if (Mode == 0) return false;
	if (Mode > 0) return true;
	static IConsoleVariable* CVarAA = IConsoleManager::Get().FindConsoleVariable(TEXT("r.AntiAliasingMethod"));
	const int32 AAMethod = CVarAA ? CVarAA->GetInt() : 0;
	// 2 = TAA, 4 = TSR; 0 = None, 1 = FXAA, 3 = MSAA do not consume the temporal responsive AA stencil bit.
	return (AAMethod == 2 || AAMethod == 4);
}

// Pass 2 parameter struct: declares IntermediateTexture as RDG-tracked shader resource
// so that RDG inserts the proper RTV→SRV barrier between Pass 1 (write) and Pass 2 (read).
BEGIN_SHADER_PARAMETER_STRUCT(FGaussianCompositePassParameters, )
	SHADER_PARAMETER_RDG_TEXTURE(Texture2D, IntermediateTexture)
	RENDER_TARGET_BINDING_SLOTS()
END_SHADER_PARAMETER_STRUCT()

//----------------------------------------------------------------------
// Console Variables for Gaussian Splatting
//----------------------------------------------------------------------

/** Show cluster debug visualization (Nanite-style coloring) */
TAutoConsoleVariable<int32> CVarShowClusterBounds(
	TEXT("gs.ShowClusterBounds"),
	0,
	TEXT("Debug visualization for Gaussian Splat clusters (Nanite-style).\n")
	TEXT("When enabled, shows cluster colors on black background (like Nanite debug view).\n")
	TEXT(" 0: Off (default)\n")
	TEXT(" 1: Show cluster colors (each cluster gets a unique random color)"),
	ECVF_RenderThreadSafe);

/** Maximum number of splats the global accumulator will allocate working buffers for.
 *  Caps VRAM usage for ViewData/sort/histogram buffers. If total visible splats exceed
 *  this budget (after Nanite LOD compaction), excess splats are simply not rendered.
 *  When budget is active, closer assets get priority (farther assets culled first).
 *  Default: 0 (unlimited). Example: 3M budget uses ~195 MB working buffers. */
TAutoConsoleVariable<int32> CVarMaxRenderBudget(
	TEXT("gs.MaxRenderBudget"),
	0,
	TEXT("Maximum number of splats to render per frame (render budget).\n")
	TEXT("Caps global accumulator buffer allocation and GPU-side visible count.\n")
	TEXT("When budget is exceeded, farther assets are culled first (closer assets have priority).\n")
	TEXT("Default: 0 (unlimited). Set to a positive value (e.g. 3000000) to limit splat count."),
	ECVF_RenderThreadSafe);

/** Debug: Force a specific LOD level for debugging LOD hierarchy */
TAutoConsoleVariable<int32> CVarDebugForceLODLevel(
	TEXT("gs.DebugForceLODLevel"),
	-1,
	TEXT("Force rendering of a specific LOD level for debugging (only affects Nanite-enabled assets).\n")
	TEXT("This ignores normal LOD selection and forces all clusters to use specified level.\n")
	TEXT(" -1: Auto - normal LOD selection based on distance/error (default)\n")
	TEXT("  0: Force leaf clusters only - render original splats (finest detail)\n")
	TEXT("  1+: Force specific LOD level (1 = first parent level, 2 = second, etc.)\n")
	TEXT("Note: Higher levels have fewer, coarser splats. Max level depends on asset size.\n")
	TEXT("Use with gs.ShowClusterBounds 2 to visualize which LOD level is being rendered."),
	ECVF_RenderThreadSafe);

/** Debug: log which render path is active (and per-proxy Nanite state) when it changes */
TAutoConsoleVariable<int32> CVarDebugRenderPath(
	TEXT("gs.DebugRenderPath"),
	0,
	TEXT("Log the active Gaussian splat render path (compaction/fallback/static-skip) and\n")
	TEXT("per-proxy Nanite state to the output log whenever it changes. Use this to verify\n")
	TEXT("whether Nanite LOD/compaction is actually being used.\n")
	TEXT(" 0: Off (default)\n")
	TEXT(" 1: Log on state change"),
	ECVF_RenderThreadSafe);

/** Composite color pipeline mode for matching UE exposure and tone mapping */
TAutoConsoleVariable<int32> CVarCompositeColorMode(
	TEXT("gs.CompositeColorMode"),
	0,
	TEXT("Gaussian Splat composite color mode:\n")
	TEXT(" 0: Exact sRGB->Linear + soft-clamped InverseACES + UE PreExposure (default)\n")
	TEXT(" 1: Pure exact sRGB->Linear + UE PreExposure (no InverseACES)\n")
	TEXT(" 2: Legacy OpenSplat4D pow(2.2) + InverseACES (0.99, no PreExposure)"),
	ECVF_RenderThreadSafe);

/** Near-plane cull distance in centimeters (matches standard 3DGS 0.2m near plane) */
TAutoConsoleVariable<float> CVarNearCullDistance(
	TEXT("gs.NearCullDistance"),
	20.0f,
	TEXT("Near-plane culling distance in UE centimeters (default: 20.0 = 0.2m).\n")
	TEXT("Splats closer to the camera than this are culled to avoid 1/z projection blowup on lens-grazing floaters.\n")
	TEXT("Set to 0 to disable near-plane culling."),
	ECVF_RenderThreadSafe);

/** Maximum projected 2D half-axis in NDC before culling oversized lens-covering floaters */
TAutoConsoleVariable<float> CVarMaxScreenAxisNDC(
	TEXT("gs.MaxScreenAxisNDC"),
	2.0f,
	TEXT("Maximum 2D projected splat half-axis in NDC (default: 2.0 = full screen width).\n")
	TEXT("Splats larger than this are culled instead of stretched into full-screen blurry veils.\n")
	TEXT("Set <= 0 to disable oversized splat culling."),
	ECVF_RenderThreadSafe);

/** Minimum linear opacity threshold below which splats are culled in CalcViewData */
TAutoConsoleVariable<float> CVarMinOpacity(
	TEXT("gs.MinOpacity"),
	0.005f,
	TEXT("Minimum linear opacity to render a splat (default: 0.005, ~1.3/255).\n")
	TEXT("Increase (e.g. 0.02 - 0.05) to strip faint hazy floaters."),
	ECVF_RenderThreadSafe);

/** Low-opacity oversized floater culling: maximum opacity considered a faint floater */
TAutoConsoleVariable<float> CVarFloaterMaxOpacity(
	TEXT("gs.FloaterMaxOpacity"),
	0.15f,
	TEXT("Opacity threshold for giant translucent floater culling (default: 0.15).\n")
	TEXT("Splats with opacity < gs.FloaterMaxOpacity AND projected half-axis > gs.FloaterMaxScreenAxisNDC are culled.\n")
	TEXT("Set <= 0 to disable."),
	ECVF_RenderThreadSafe);

/** Low-opacity oversized floater culling: maximum projected NDC half-axis for faint splats */
TAutoConsoleVariable<float> CVarFloaterMaxScreenAxisNDC(
	TEXT("gs.FloaterMaxScreenAxisNDC"),
	0.35f,
	TEXT("Maximum NDC half-axis allowed for low-opacity splats (< gs.FloaterMaxOpacity). Default: 0.35.\n")
	TEXT("Removes giant near-camera transparent blurry smudges without touching opaque geometry or fine detail.\n")
	TEXT("Set <= 0 to disable."),
	ECVF_RenderThreadSafe);

/** Whether to overwrite UE VelocityTexture (RT1) during transparent splat rasterization */
TAutoConsoleVariable<int32> CVarWriteVelocity(
	TEXT("gs.WriteVelocity"),
	0,
	TEXT("Write splat center motion vectors to UE VelocityTexture (RT1) during splat pass.\n")
	TEXT(" 0: Off (default) - prevents faint near-camera transparent splats from overwriting background\n")
	TEXT("    velocity and causing TSR/MotionBlur blurry smudges when moving the camera/head.\n")
	TEXT("    Responsive AA stencil (0x08) remains active to prevent temporal ghosting.\n")
	TEXT(" 1: On - legacy behavior."),
	ECVF_RenderThreadSafe);

// Export for other modules
int32 GGaussianSplatShowClusterBounds = 0;

// LOD error threshold lower bound. Mirrors GaussianSplatRenderConstants::MinLODErrorThreshold
// in GaussianSplatRenderer.cpp (kept file-local because it's only used in two files; if a
// third consumer appears, hoist to a shared header).
namespace NanoGSConstants
{
	constexpr float MinLODErrorThreshold = 0.1f;
}

// Helper to get the renderer module
static IRendererModule& GetRendererModuleRef()
{
	return FModuleManager::GetModuleChecked<IRendererModule>("Renderer");
}

void FNanoGSModule::StartupModule()
{
	// Register the shader directory so we can use our custom shaders
	FString PluginShaderDir = FPaths::Combine(IPluginManager::Get().FindPlugin(TEXT("AdaShareGS2UE"))->GetBaseDir(), TEXT("Shaders"));
	AddShaderSourceDirectoryMapping(TEXT("/Plugin/NanoGS"), PluginShaderDir);

	// Allocate the global accumulator (buffers are created lazily on first render)
	GlobalAccumulator = MakeUnique<FGaussianGlobalAccumulator>();

	// Register post-opaque render delegate for rendering
	PostOpaqueRenderDelegateHandle = GetRendererModuleRef().RegisterPostOpaqueRenderDelegate(
		FPostOpaqueRenderDelegate::CreateRaw(this, &FNanoGSModule::OnPostOpaqueRender_RenderThread));

	// Defer view extension creation until GEngine is valid
	// (StartupModule runs before GEngine is initialized, causing an ensure failure)
	#if UE_VERSION_OLDER_THAN(5, 8, 0)
	PostEngineInitDelegateHandle = FCoreDelegates::OnPostEngineInit.AddRaw(this, &FNanoGSModule::OnPostEngineInit);
#else
	PostEngineInitDelegateHandle = FCoreDelegates::GetOnPostEngineInit().AddRaw(this, &FNanoGSModule::OnPostEngineInit);
#endif

	UE_LOG(LogTemp, Log, TEXT("GaussianSplatting module started. Shader directory: %s"), *PluginShaderDir);
}

// The cluster culling compute shaders are SM6-only (see ShouldCompilePermutation in
// GaussianSplatShaders.h): they bind 9 UAVs, which exceeds the SM5 / feature level 11.0
// limit of 8, so they are not compiled at all on those platforms. Everything else still
// loads and runs — this is a non-fatal capability check that explains the (possibly
// incomplete) result instead of failing. It never changes the RHI or any project setting;
// it only reports and, in an interactive editor session, tells the user how to fix it.
static void WarnIfSM6Unsupported()
{
	const bool bFeatureLevelOK = (GMaxRHIFeatureLevel >= ERHIFeatureLevel::SM6);
	const FString RHIName = (GDynamicRHI != nullptr) ? FString(GDynamicRHI->GetName()) : FString(TEXT("Unknown"));
	const bool bRHIOK = RHIName.Equals(TEXT("D3D12"), ESearchCase::IgnoreCase);

	if (bFeatureLevelOK && bRHIOK)
	{
		return; // DirectX 12 + Shader Model 6 present, nothing to report
	}

	UE_LOG(LogTemp, Warning,
		TEXT("GaussianSplatting: DirectX 12 + Shader Model 6 are required, but this run uses RHI=%s / ShaderModel=%s. ")
		TEXT("The plugin stays loaded and everything else works; only the GPU cluster culling step is skipped, ")
		TEXT("which can make Gaussian splats render incompletely or not at all. ")
		TEXT("Fix: Edit > Project Settings > Platforms > Windows > Default RHI = DirectX 12, then restart the editor."),
		*RHIName, bFeatureLevelOK ? TEXT("SM6+") : TEXT("below SM6"));

	// Never block automation (commandlets, unattended runs, build machines) or non-editor
	// targets with a modal dialog. The UE 5.8 FMessageDialog::Open overload with a default
	// return value also logs instead of prompting when running unattended, so this is belt
	// and braces.
	if (!GIsEditor || !FSlateApplication::IsInitialized() || FApp::IsUnattended() || GIsBuildMachine)
	{
		return;
	}

	// Only ever prompt once per process, regardless of how many times this runs.
	static bool bAlreadyWarned = false;
	if (bAlreadyWarned)
	{
		return;
	}
	bAlreadyWarned = true;

	const FString LanguageName = FInternationalization::Get().GetCurrentLanguage()->GetName();
	const bool bChinese = LanguageName.StartsWith(TEXT("zh"), ESearchCase::IgnoreCase);

	FText Title;
	FText Message;
	if (bChinese)
	{
		Title = FText::FromString(TEXT("AdaShareGS2UE —— 需要 DirectX 12 + 着色器模型 6"));
		Message = FText::FromString(FString::Printf(
			TEXT("检测到当前环境不满足本插件的图形要求：\n\n")
			TEXT("  当前 RHI：%s\n")
			TEXT("  当前着色器模型：%s\n")
			TEXT("  要求：DirectX 12 + 着色器模型 6（SM6）\n\n")
			TEXT("插件已正常加载，不会导致编译或启动失败；但受限于平台，GPU 簇剔除步骤会被跳过，")
			TEXT("高斯泼溅可能显示不完整或完全不可见。\n\n")
			TEXT("解决办法：\n")
			TEXT("  1. 打开 编辑 → 项目设置 → 平台 → Windows\n")
			TEXT("  2. 将「默认 RHI」设置为 DirectX 12\n")
			TEXT("  3. 保存并重启编辑器\n\n")
			TEXT("（本次运行仅提示一次。）"),
			*RHIName, bFeatureLevelOK ? TEXT("SM6+") : TEXT("低于 SM6")));
	}
	else
	{
		Title = FText::FromString(TEXT("AdaShareGS2UE - DirectX 12 + Shader Model 6 Required"));
		Message = FText::FromString(FString::Printf(
			TEXT("The current environment does not meet this plugin's graphics requirements:\n\n")
			TEXT("  Current RHI: %s\n")
			TEXT("  Current shader model: %s\n")
			TEXT("  Required: DirectX 12 + Shader Model 6 (SM6)\n\n")
			TEXT("The plugin has loaded normally and will not fail to compile or start; however, the GPU cluster ")
			TEXT("culling step is skipped on this platform, which may make Gaussian splats render incompletely ")
			TEXT("or not at all.\n\n")
			TEXT("To fix:\n")
			TEXT("  1. Open Edit > Project Settings > Platforms > Windows\n")
			TEXT("  2. Set 'Default RHI' to DirectX 12\n")
			TEXT("  3. Save and restart the editor\n\n")
			TEXT("(This message is shown only once per run.)"),
			*RHIName, bFeatureLevelOK ? TEXT("SM6+") : TEXT("below SM6")));
	}

	FMessageDialog::Open(EAppMsgType::Ok, EAppReturnType::Ok, Message, Title);
}

void FNanoGSModule::OnPostEngineInit()
{
	// Skip view extension creation during cooking/commandlet — GEngine is null in those contexts
	if (IsRunningCommandlet() || !GEngine)
	{
		UE_LOG(LogTemp, Log, TEXT("GaussianSplatting: Skipping ViewExtension creation (commandlet/cook mode)"));
		return;
	}

	// Now GEngine is valid — safe to create the view extension
	ViewExtension = FSceneViewExtensions::NewExtension<FGaussianSplatViewExtension>();

	if (!ViewExtension.IsValid())
	{
		UE_LOG(LogTemp, Error, TEXT("GaussianSplatting: Failed to create ViewExtension!"));
	}
	else
	{
		UE_LOG(LogTemp, Log, TEXT("GaussianSplatting: ViewExtension created successfully (deferred init)"));
	}

	// Non-fatal graphics capability check (DirectX 12 + Shader Model 6). Never fails the
	// load; only logs and, in an interactive editor session, prompts once.
	WarnIfSM6Unsupported();
}

void FNanoGSModule::OnPostOpaqueRender_RenderThread(FPostOpaqueRenderParameters& Parameters)
{
	FGaussianSplatViewExtension* Ext = FGaussianSplatViewExtension::Get();
	if (!Ext || !Parameters.GraphBuilder || !Parameters.View)
	{
		return;
	}

	FRDGBuilder& GraphBuilder = *Parameters.GraphBuilder;
	const FSceneView* SceneView = reinterpret_cast<const FSceneView*>(Parameters.View);
	const bool bStereoEye = IStereoRendering::IsStereoEyeView(*SceneView);

	// Collision view modes (Collision Pawn / Collision Visibility) must show the
	// collision geometry only. Splats are composited here, in a post-opaque pass the
	// engine's collision view knows nothing about, so they would otherwise paint the
	// full-colour model right over the collision shapes. Give way: the scene proxy
	// draws its AggGeom instead.
	if (SceneView->Family != nullptr)
	{
		const FEngineShowFlags& ShowFlags = SceneView->Family->EngineShowFlags;
		if (ShowFlags.CollisionVisibility || ShowFlags.CollisionPawn)
		{
			return;
		}
	}

	TArray<FGaussianSplatSceneProxy*> Proxies;
	Ext->GetRegisteredProxies(Proxies);

	if (Proxies.Num() == 0)
	{
		return;
	}

	FRDGTexture* ColorTexture = Parameters.ColorTexture;
	FRDGTexture* DepthTexture = Parameters.DepthTexture;
	FRDGTexture* VelocityTexture = Parameters.VelocityTexture;
	if (!ColorTexture)
	{
		return;
	}

	int32 DebugMode = CVarShowClusterBounds.GetValueOnRenderThread();

	// Create intermediate render target for sRGB-space alpha blending.
	// Gaussian splatting trains in sRGB space, so blending must happen in sRGB space
	// to produce correct colors. After compositing, we convert sRGB→linear for SceneColor.
	// PF_B8G8R8A8 (32-bit) cuts overdraw ROP/VRAM bandwidth in half vs PF_FloatRGBA (64-bit).
	const EPixelFormat IntermediateFormat = (CVarIntermediateFormat.GetValueOnRenderThread() != 0)
		? PF_B8G8R8A8
		: PF_FloatRGBA;
	FRDGTextureDesc IntermediateDesc = FRDGTextureDesc::Create2D(
		ColorTexture->Desc.Extent,
		IntermediateFormat,
		FClearValueBinding(FLinearColor::Transparent),
		TexCreate_RenderTargetable | TexCreate_ShaderResource);
	FRDGTexture* IntermediateTexture = GraphBuilder.CreateTexture(IntermediateDesc, TEXT("GaussianSplatIntermediateRT"));

	// Pass 1: Render splats to intermediate RT (sRGB blending)
	FRenderTargetParameters* Pass1Parameters = GraphBuilder.AllocParameters<FRenderTargetParameters>();
	Pass1Parameters->RenderTargets[0] = FRenderTargetBinding(IntermediateTexture, ERenderTargetLoadAction::EClear);
	// Bind velocity texture only when explicitly enabled (gs.WriteVelocity 1).
	// Leaving RT1 unbound by default prevents faint near-camera transparent splats
	// from overwriting background velocity and causing TSR/MotionBlur smears on head motion.
	if (VelocityTexture && CVarWriteVelocity.GetValueOnRenderThread() != 0)
	{
		Pass1Parameters->RenderTargets[1] = FRenderTargetBinding(VelocityTexture, ERenderTargetLoadAction::ELoad);
	}
	if (DepthTexture)
	{
		const bool bWriteStencil = ShouldWriteGaussianSplatStencil();
		Pass1Parameters->RenderTargets.DepthStencil = FDepthStencilBinding(
			DepthTexture,
			ERenderTargetLoadAction::ELoad,
			ERenderTargetLoadAction::ELoad,
			bWriteStencil ? FExclusiveDepthStencil::DepthRead_StencilWrite : FExclusiveDepthStencil::DepthRead_StencilRead
		);
	}

	if (!GlobalAccumulator.IsValid())
	{
		return;
	}

	//------------------------------------------------------------------
	// GLOBAL ACCUMULATOR PATH: Phase 1 (per-proxy CalcViewData) +
	// Phase 2 (single CalcDistances + RadixSort) + single DrawSplats
	//------------------------------------------------------------------

		// Build the list of visible proxies and compute total splat count (CPU-side)
		struct FProxyRenderInfo
		{
			FGaussianSplatSceneProxy* Proxy;
			FMatrix LocalToWorld;
			uint32 GlobalBaseOffset;
			bool bUseLODRendering;
			float DistanceToCamera;  // For budget priority sorting (closer = higher priority)
		};
		TArray<FProxyRenderInfo> VisibleProxies;
		uint32 TotalSplatCount = 0;
		bool bAllNanite = true;  // True if every visible proxy supports compaction

		FVector CameraLocation = SceneView->ViewLocation;

		for (FGaussianSplatSceneProxy* Proxy : Proxies)
		{
			if (!Proxy) continue;
			if (&Proxy->GetScene() != SceneView->Family->Scene) continue;
			if (!Proxy->IsShown(SceneView)) continue;

			const FBoxSphereBounds& Bounds = Proxy->GetBounds();
			if (!SceneView->ViewFrustum.IntersectBox(Bounds.Origin, Bounds.BoxExtent)) continue;

			FGaussianSplatGPUResources* GPUResources = Proxy->GetGPUResources();
			if (!GPUResources || !GPUResources->IsValid()) continue;

			FProxyRenderInfo Info;
			Info.Proxy = Proxy;
			Info.LocalToWorld = Proxy->GetLocalToWorld();
			Info.GlobalBaseOffset = 0;  // Will be computed after sorting
			Info.bUseLODRendering = GPUResources->bEnableNanite && GPUResources->bHasLODSplats;
			Info.DistanceToCamera = FVector::Dist(Bounds.Origin, CameraLocation);
			VisibleProxies.Add(Info);

			// All proxies must support Nanite compaction for the fast global path
			if (!GPUResources->bEnableNanite || !GPUResources->bHasClusterData || !GPUResources->bSupportsCompaction)
			{
				bAllNanite = false;
			}
		}

		// Sort by distance: closer proxies first (get budget priority when MaxRenderBudget is active)
		VisibleProxies.Sort([](const FProxyRenderInfo& A, const FProxyRenderInfo& B)
		{
			return A.DistanceToCamera < B.DistanceToCamera;
		});

		// Compute GlobalBaseOffset and TotalSplatCount after sorting
		for (FProxyRenderInfo& Info : VisibleProxies)
		{
			Info.GlobalBaseOffset = TotalSplatCount;
			TotalSplatCount += (uint32)Info.Proxy->GetSplatCount();
		}

		// Safety: global accumulator only supports up to MAX_PROXY_COUNT proxies
		if ((uint32)VisibleProxies.Num() > FGaussianGlobalAccumulator::MAX_PROXY_COUNT)
		{
			bAllNanite = false;
		}

		if (TotalSplatCount == 0)
		{
			return;
		}

		// Check camera-static skip: if nothing has changed, skip Phase 1+2 and reuse cached sort
		// Use ProjectionNoAAMatrix to ignore TSR/TAA per-frame jitter that changes every frame
#if UE_VERSION_OLDER_THAN(5, 8, 0)
		FMatrix CurrentVP = SceneView->ViewMatrices.GetViewMatrix() * SceneView->ViewMatrices.GetProjectionNoAAMatrix();
#else
		FMatrix CurrentVP = SceneView->ViewMatrices.GetWorldToView() * SceneView->ViewMatrices.GetProjectionNoAAMatrix();
#endif
		int32 CurrentDebugMode = DebugMode;
		int32 CurrentDebugForceLODLevel = CVarDebugForceLODLevel.GetValueOnRenderThread();

		// Each eye needs its own projection. The shared accumulator may be
		// overwritten by the other eye before this RDG pass executes.
		const bool bCompactVisible = CVarCompactVisible.GetValueOnRenderThread() != 0 && !bAllNanite &&
			FMath::DivideAndRoundUp(TotalSplatCount, 256u) <= FGaussianGlobalAccumulator::MAX_PROXY_COUNT;
		bool bCanSkip = !bStereoEye && GlobalAccumulator->bHasCachedSortData &&
			GlobalAccumulator->bCachedVisibleCompaction == bCompactVisible &&
			GlobalAccumulator->CachedTotalSplatCount == TotalSplatCount &&
			GlobalAccumulator->CachedViewProjectionMatrix.Equals(CurrentVP, 0.0f);

		if (bCanSkip)
		{
			for (const FProxyRenderInfo& Info : VisibleProxies)
			{
				FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
				float ProxyErrorThreshold = FMath::Max(NanoGSConstants::MinLODErrorThreshold, Info.Proxy->GetLODErrorThreshold());
				if (!GPUResources->bHasCachedSortData ||
					!GPUResources->CachedViewProjectionMatrix.Equals(CurrentVP, 0.0f) ||
					!GPUResources->CachedLocalToWorld.Equals(Info.LocalToWorld, 0.0f) ||
					GPUResources->CachedOpacityScale != Info.Proxy->GetOpacityScale() ||
					GPUResources->CachedSplatScale != Info.Proxy->GetSplatScale() ||
					GPUResources->CachedErrorThreshold != ProxyErrorThreshold ||
					GPUResources->CachedDebugMode != CurrentDebugMode ||
					GPUResources->CachedDebugForceLODLevel != CurrentDebugForceLODLevel ||
					// Fracture: new bone deltas must re-run CalcViewData + the sort
					GPUResources->bBoneDeltasDirty ||
					// Dynamic 4DGS streaming: new frame uploaded in-place must re-run CalcViewData + sort
					GPUResources->CachedDynamicFrameRevision != GPUResources->DynamicFrameRevision ||
					(GPUResources->bIs4D && GPUResources->CachedCurrentTime != GPUResources->CurrentTime))
				{
					bCanSkip = false;
					break;
				}
			}
		}

		// Grab index buffer from the first proxy (all proxies use identical quad geometry)
		FBufferRHIRef SharedIndexBuffer;
		if (VisibleProxies.Num() > 0)
		{
			FGaussianSplatGPUResources* FirstRes = VisibleProxies[0].Proxy->GetGPUResources();
			SharedIndexBuffer = FirstRes ? FirstRes->IndexBuffer : FBufferRHIRef();
		}

		FGaussianGlobalAccumulator* RawAccumulator = GlobalAccumulator.Get();

		// Read render budget for global accumulator buffer cap.
		// Disable budget when forcing LOD level — the debug command needs to show
		// all assets regardless of splat count (user expects to see quality vs performance).
		int32 BudgetVal = CVarMaxRenderBudget.GetValueOnRenderThread();
		uint32 MaxRenderBudget = (BudgetVal > 0) ? (uint32)BudgetVal : 0;
		if (CurrentDebugForceLODLevel >= 0)
		{
			MaxRenderBudget = 0;  // Unlimited — debug mode overrides budget
		}

		// DIAGNOSTIC (gs.DebugRenderPath): log the active render path + per-proxy
		// Nanite state whenever it changes, so users can verify whether Nanite
		// LOD/compaction is actually in effect.
		if (CVarDebugRenderPath.GetValueOnRenderThread() != 0)
		{
			FString Diag = FString::Printf(TEXT("path=%s skip=%d budget=%u proxies=%d"),
				bAllNanite ? TEXT("NaniteCompaction") : TEXT("Fallback"), bCanSkip ? 1 : 0,
				MaxRenderBudget, VisibleProxies.Num());
			for (const FProxyRenderInfo& Info : VisibleProxies)
			{
				FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
				const FString AssetName = GPUResources ? GPUResources->GetAssetName() : FString();
				Diag += FString::Printf(
					TEXT(" | %s: splats=%d nanite=%d cluster=%d lodSplats=%d compaction=%d"),
					*AssetName, Info.Proxy->GetSplatCount(),
					GPUResources ? GPUResources->bEnableNanite : 0,
					GPUResources ? GPUResources->bHasClusterData : 0,
					GPUResources ? GPUResources->LODSplatCount : 0,
					GPUResources ? GPUResources->bSupportsCompaction : 0);
			}
			if (Diag != LastRenderPathDiag)
			{
				LastRenderPathDiag = Diag;
				UE_LOG(LogTemp, Log, TEXT("NanoGS render path: %s"), *Diag);
			}
		}

		GraphBuilder.AddPass(
			RDG_EVENT_NAME("GaussianSplat_RenderToIntermediate"),
			Pass1Parameters,
			ERDGPassFlags::Raster,
			[SceneView, VisibleProxies, TotalSplatCount, bCanSkip, bAllNanite, RawAccumulator,
			 SharedIndexBuffer, CurrentVP, CurrentDebugMode, bStereoEye, bCompactVisible,
			 CurrentDebugForceLODLevel, DebugMode, MaxRenderBudget](FRHICommandListImmediate& RHICmdList)
			{
				if (!SceneView) return;
				SCOPED_DRAW_EVENT(RHICmdList, GaussianSplatRendering_Global);

				// SAFETY CHECK: Re-validate all proxies before rendering.
				// Proxies may have been destroyed between when we built VisibleProxies
				// and when this lambda executes (RDG deferred execution).
				// We need to rebuild the list with only valid proxies.
				TArray<FProxyRenderInfo> ValidProxies;
				ValidProxies.Reserve(VisibleProxies.Num());
				uint32 NewTotalSplatCount = 0;

				for (const auto& Info : VisibleProxies)
				{
					// Check if proxy is still valid (not destroyed or pending destruction)
					if (Info.Proxy && Info.Proxy->IsValidForRendering())
					{
						FProxyRenderInfo ValidInfo = Info;
						ValidInfo.GlobalBaseOffset = NewTotalSplatCount;
						NewTotalSplatCount += (uint32)Info.Proxy->GetSplatCount();
						ValidProxies.Add(ValidInfo);
					}
				}

				// If no valid proxies remain, skip rendering entirely
				if (ValidProxies.Num() == 0 || NewTotalSplatCount == 0)
				{
					return;
				}

				// Invalidate cache skip if the proxy list changed (some proxies were destroyed)
				// This ensures we don't use stale cached data when the scene has changed
				// RDG may execute another viewport/eye before this pass. Recheck
				// shared cache identity at execution time, not just graph setup.
				bool bCanSkipAdjusted = bCanSkip && RawAccumulator->bHasCachedSortData &&
					RawAccumulator->CachedViewProjectionMatrix.Equals(CurrentVP, 0.0f);
				if (ValidProxies.Num() != VisibleProxies.Num() || NewTotalSplatCount != TotalSplatCount)
				{
					bCanSkipAdjusted = false;
					// Also invalidate the global accumulator cache since proxy set changed
					RawAccumulator->bHasCachedSortData = false;
				}

				// Initialize color textures (deferred init) - only for valid proxies
				for (const auto& Info : ValidProxies)
				{
					Info.Proxy->TryInitializeColorTexture(RHICmdList);
				}

				// Ensure global buffers are large enough for all splats
				RawAccumulator->ResizeIfNeeded(RHICmdList, NewTotalSplatCount);

				// Re-check if all valid proxies support Nanite compaction
				bool bAllValidNanite = true;
				for (const auto& Info : ValidProxies)
				{
					FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
					if (!GPUResources || !GPUResources->bEnableNanite || !GPUResources->bHasClusterData || !GPUResources->bSupportsCompaction)
					{
						bAllValidNanite = false;
						break;
					}
				}

				// Cap to MAX_PROXY_COUNT
				if ((uint32)ValidProxies.Num() > FGaussianGlobalAccumulator::MAX_PROXY_COUNT)
				{
					bAllValidNanite = false;
				}

				if (bAllValidNanite)
				{
					//==================================================
					// GLOBAL + COMPACTION PATH
					// All proxies are Nanite-enabled: GPU compaction
					// reduces working set from TotalSplatCount → TotalVisible
					// (~140x reduction at LOD5 for a 719K-splat tile).
					//==================================================

					// Ensure fixed-size prefix-sum buffers exist (allocated once)
					RawAccumulator->EnsureCompactionBuffersAllocated(RHICmdList);

					if (!bCanSkipAdjusted)
					{
						// --------------------------------------------------
						// Phase 0: Per-proxy culling + compaction + indirect args
						// Early-out: skip proxies once cumulative splat count
						// exceeds MaxRenderBudget (CPU-side estimate using total
						// splat count as conservative upper bound for visible count).
						// Proxies are sorted by distance, so closer ones get priority.
						// --------------------------------------------------
						int32 NumProcessedProxies = 0;
						uint32 CumulativeSplatCount = 0;

						for (const auto& Info : ValidProxies)
						{
							// Budget early-out: if cumulative total already exceeds budget,
							// skip culling/compaction for remaining (farther) proxies
							if (MaxRenderBudget > 0 && CumulativeSplatCount >= MaxRenderBudget)
							{
								break;
							}

							FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
							if (!GPUResources) continue;  // Extra safety check
							int32 SplatCount = Info.Proxy->GetSplatCount();
							int32 OriginalSplatCount = SplatCount - GPUResources->LODSplatCount;

							// Cluster culling → fills ClusterVisibilityBitmap
							FGaussianSplatRenderer::DispatchClusterCulling(
								RHICmdList, *SceneView, GPUResources,
								Info.LocalToWorld, Info.Proxy->GetLODErrorThreshold(), Info.bUseLODRendering,
								Info.Proxy->GetMaxDrawDistance());

							// Compact → fills CompactedSplatIndices + VisibleSplatCountBuffer
							FGaussianSplatRenderer::DispatchCompactSplats(
								RHICmdList, GPUResources,
								SplatCount, OriginalSplatCount, Info.bUseLODRendering);

							// PrepareIndirectArgs → fills IndirectDispatchArgsBuffer for CalcViewData
							FGaussianSplatRenderer::DispatchPrepareIndirectArgs(RHICmdList, GPUResources);

							CumulativeSplatCount += (uint32)SplatCount;
							NumProcessedProxies++;
						}

						// --------------------------------------------------
						// Phase 1: Gather visible counts + GPU prefix sum
						// Only gather from proxies that were actually processed
						// --------------------------------------------------
						for (int32 i = 0; i < NumProcessedProxies; i++)
						{
							FGaussianSplatGPUResources* GPUResources = ValidProxies[i].Proxy->GetGPUResources();
							if (!GPUResources) continue;  // Extra safety check
							FGaussianSplatRenderer::DispatchGatherVisibleCount(
								RHICmdList, GPUResources, RawAccumulator, i);
						}

						// Single 1-thread dispatch: computes prefix sums + writes all indirect args
						FGaussianSplatRenderer::DispatchPrefixSumVisibleCounts(
							RHICmdList, RawAccumulator, NumProcessedProxies, MaxRenderBudget);

						// --------------------------------------------------
						// Phase 2: Per-proxy CalcViewData → global buffer
						// (indirect dispatch, only visible splats per proxy)
						// Only process proxies that went through culling/compaction
						// --------------------------------------------------
						for (int32 i = 0; i < NumProcessedProxies; i++)
						{
							const auto& Info = ValidProxies[i];
							FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
							if (!GPUResources) continue;  // Extra safety check
							int32 SplatCount = Info.Proxy->GetSplatCount();
							int32 OriginalSplatCount = SplatCount - GPUResources->LODSplatCount;

							FGaussianSplatRenderer::DispatchCalcViewDataCompactedGlobal(
								RHICmdList, *SceneView, GPUResources,
								Info.LocalToWorld,
								SplatCount,
								OriginalSplatCount,
								Info.Proxy->GetSHOrder(),
								Info.Proxy->GetOpacityScale(),
								Info.Proxy->GetSplatScale(),
								i,
								RawAccumulator,
								MaxRenderBudget,
								Info.Proxy->GetMaxDrawDistance(),
								Info.Proxy->GetFadeOutStartDistance());
						}

						// --------------------------------------------------
						// Phase 3: Single global CalcDistances + RadixSort
						// (all indirect — count driven by GPU prefix sum)
						//
						// Sort-interval optimization: re-sort only every Nth
						// camera-moved frame. Between sorts the previous depth
						// order is reused (slight blend-order error only). The
						// radix sort over all visible splats is the dominant
						// per-frame cost on large scenes.
						// --------------------------------------------------
						int32 SortInterval = 1;
						for (const auto& Info : ValidProxies)
						{
							SortInterval = FMath::Max(SortInterval, Info.Proxy->GetSortEveryNthFrame());
						}
						RawAccumulator->SortFrameCounter++;
						const bool bRunSort = bStereoEye || !RawAccumulator->bHasCachedSortData ||
							SortInterval <= 1 ||
							(RawAccumulator->SortFrameCounter % SortInterval) == 1;
						if (bRunSort)
						{
							FGaussianSplatRenderer::DispatchCalcDistancesGlobalIndirect(RHICmdList, RawAccumulator);
							FGaussianSplatRenderer::DispatchRadixSortGlobalIndirect(RHICmdList, RawAccumulator);
						}

						// Update caches — only for processed proxies
						RawAccumulator->bHasCachedSortData = true;
						RawAccumulator->CachedTotalSplatCount = NewTotalSplatCount;
						RawAccumulator->CachedViewProjectionMatrix = CurrentVP;

						for (int32 i = 0; i < ValidProxies.Num(); i++)
						{
							FGaussianSplatGPUResources* GPUResources = ValidProxies[i].Proxy->GetGPUResources();
							if (!GPUResources) continue;

							if (i < NumProcessedProxies)
							{
								const auto& Info = ValidProxies[i];
								GPUResources->CachedViewProjectionMatrix = CurrentVP;
								GPUResources->CachedLocalToWorld = Info.LocalToWorld;
								GPUResources->CachedOpacityScale = Info.Proxy->GetOpacityScale();
								GPUResources->CachedSplatScale = Info.Proxy->GetSplatScale();
								GPUResources->CachedErrorThreshold = FMath::Max(0.1f, Info.Proxy->GetLODErrorThreshold());
								GPUResources->CachedDebugMode = CurrentDebugMode;
								GPUResources->CachedDebugForceLODLevel = CurrentDebugForceLODLevel;
								GPUResources->CachedCurrentTime = GPUResources->CurrentTime;
								GPUResources->CachedDynamicFrameRevision = GPUResources->DynamicFrameRevision;
								GPUResources->bHasCachedSortData = true;
							}
							else
							{
								// Invalidate cache for budget-skipped proxies so they
								// don't block the camera-static skip check
								GPUResources->bHasCachedSortData = false;
							}
						}
					}

					// Single draw call — instance count from GlobalDrawIndirectArgsBuffer
					const float DrawSharpness = (ValidProxies.Num() > 0 && ValidProxies[0].Proxy)
						? ValidProxies[0].Proxy->GetGaussianSharpness()
						: 4.0f;
					FGaussianSplatRenderer::DrawSplatsGlobalIndirect(
						RHICmdList, *SceneView, RawAccumulator, SharedIndexBuffer, DebugMode, DrawSharpness);
				}
				else
				{
					//==================================================
					// NON-COMPACTION GLOBAL PATH (fallback)
					// Not all proxies are Nanite-enabled.
					// Sorts all NewTotalSplatCount splats (no compaction benefit).
					// Still provides correct cross-tile alpha blending.
					//==================================================

					// Cap splat count to render budget (CPU-side enforcement)
					uint32 CappedTotalSplatCount = NewTotalSplatCount;
					if (MaxRenderBudget > 0 && CappedTotalSplatCount > MaxRenderBudget)
					{
						CappedTotalSplatCount = MaxRenderBudget;
					}

					if (!bCanSkipAdjusted)
					{
						// --------------------------------------------------
						// Phase 1: Per-proxy ClusterCulling + CalcViewData
						// --------------------------------------------------
						for (const auto& Info : ValidProxies)
						{
							// Skip proxies that would write beyond the render budget
							if (MaxRenderBudget > 0 && Info.GlobalBaseOffset >= MaxRenderBudget)
							{
								break;  // All subsequent proxies also exceed the budget
							}

							FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
							if (!GPUResources) continue;  // Extra safety check

							// Cluster culling for Nanite-enabled proxies
							if (GPUResources->bEnableNanite && GPUResources->bHasClusterData)
							{
								FGaussianSplatRenderer::DispatchClusterCulling(
									RHICmdList, *SceneView, GPUResources,
									Info.LocalToWorld, Info.Proxy->GetLODErrorThreshold(), Info.bUseLODRendering,
									Info.Proxy->GetMaxDrawDistance());
							}

							// CalcViewData → writes to GlobalViewDataBuffer at GlobalBaseOffset
							FGaussianSplatRenderer::DispatchCalcViewDataGlobal(
								RHICmdList, *SceneView, GPUResources,
								Info.LocalToWorld,
								Info.Proxy->GetSplatCount(),
								Info.Proxy->GetSHOrder(),
								Info.Proxy->GetOpacityScale(),
								Info.Proxy->GetSplatScale(),
								Info.bUseLODRendering,
								Info.GlobalBaseOffset,
								RawAccumulator,
								Info.Proxy->GetMaxDrawDistance(),
								Info.Proxy->GetFadeOutStartDistance());
						}

						// --------------------------------------------------
						// Phase 2: Compact visible splats OR full CalcDistances + RadixSort
						// --------------------------------------------------
						const uint32 CurFrameNumber = SceneView->Family ? SceneView->Family->FrameNumber : MAX_uint32;
						const bool bCanReuseStereoSort =
							bStereoEye &&
							!bCompactVisible &&
							SceneView->StereoViewIndex > 0 &&
							CVarStereoShareSort.GetValueOnRenderThread() != 0 &&
							RawAccumulator->bHasCachedSortData &&
							!RawAccumulator->bCachedVisibleCompaction &&
							RawAccumulator->LastStereoSortFrameNumber == CurFrameNumber &&
							RawAccumulator->CachedTotalSplatCount == NewTotalSplatCount &&
							CurFrameNumber != MAX_uint32;

						const bool bUseCompactVisible = bCanReuseStereoSort
							? RawAccumulator->bCachedVisibleCompaction
							: (bCompactVisible && CappedTotalSplatCount > 0 &&
								FMath::DivideAndRoundUp(CappedTotalSplatCount, 256u) <= FGaussianGlobalAccumulator::MAX_PROXY_COUNT);

						if (!bCanReuseStereoSort)
						{
							if (bUseCompactVisible)
							{
								// Stable compaction keeps equal-depth blend order unchanged.
								// Membership may change, so compacted lists must be sorted again.
								FGaussianSplatRenderer::DispatchCompactVisibleGlobal(RHICmdList, RawAccumulator, CappedTotalSplatCount);
								FGaussianSplatRenderer::DispatchRadixSortGlobalIndirect(RHICmdList, RawAccumulator);
							}
							else
							{
								int32 SortInterval = 1;
								for (const auto& Info : ValidProxies)
								{
									SortInterval = FMath::Max(SortInterval, Info.Proxy->GetSortEveryNthFrame());
								}
								RawAccumulator->SortFrameCounter++;
								const bool bRunSort = bStereoEye || !RawAccumulator->bHasCachedSortData ||
									SortInterval <= 1 ||
									(RawAccumulator->SortFrameCounter % SortInterval) == 1;
								if (bRunSort)
								{
									FGaussianSplatRenderer::DispatchCalcDistancesGlobal(RHICmdList, RawAccumulator, (int32)CappedTotalSplatCount);
									FGaussianSplatRenderer::DispatchRadixSortGlobal(RHICmdList, RawAccumulator, (int32)CappedTotalSplatCount);
								}
							}
							if (bStereoEye && SceneView->StereoViewIndex == 0)
							{
								RawAccumulator->LastStereoSortFrameNumber = CurFrameNumber;
							}
						}

						// Update caches
						RawAccumulator->bCachedVisibleCompaction = bUseCompactVisible;
						RawAccumulator->bHasCachedSortData = true;
						RawAccumulator->CachedTotalSplatCount = NewTotalSplatCount;
						RawAccumulator->CachedViewProjectionMatrix = CurrentVP;

						for (const auto& Info : ValidProxies)
						{
							FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
							if (!GPUResources) continue;  // Extra safety check
							GPUResources->CachedViewProjectionMatrix = CurrentVP;
							GPUResources->CachedLocalToWorld = Info.LocalToWorld;
							GPUResources->CachedOpacityScale = Info.Proxy->GetOpacityScale();
							GPUResources->CachedSplatScale = Info.Proxy->GetSplatScale();

							GPUResources->CachedErrorThreshold = FMath::Max(0.1f, Info.Proxy->GetLODErrorThreshold());
							GPUResources->CachedDebugMode = CurrentDebugMode;
							GPUResources->CachedDebugForceLODLevel = CurrentDebugForceLODLevel;
							GPUResources->CachedCurrentTime = GPUResources->CurrentTime;
							GPUResources->CachedDynamicFrameRevision = GPUResources->DynamicFrameRevision;
							GPUResources->bHasCachedSortData = true;
						}
					}

					// Single draw call for ALL proxies (capped to render budget)
					const float DrawSharpness = (ValidProxies.Num() > 0 && ValidProxies[0].Proxy)
						? ValidProxies[0].Proxy->GetGaussianSharpness()
						: 4.0f;
					if (RawAccumulator->bCachedVisibleCompaction)
					{
						FGaussianSplatRenderer::DrawSplatsGlobalIndirect(
							RHICmdList, *SceneView, RawAccumulator, SharedIndexBuffer, DebugMode, DrawSharpness);
					}
					else
					{
						FGaussianSplatRenderer::DrawSplatsGlobal(
							RHICmdList, *SceneView, RawAccumulator,
							SharedIndexBuffer, (int32)CappedTotalSplatCount, DebugMode, DrawSharpness);
					}
				}
			}
		);

		// Pass 2: Composite intermediate sRGB RT onto SceneColor (sRGB → linear conversion)
		// Use FGaussianCompositePassParameters to declare IntermediateTexture as an RDG-tracked
		// shader resource input. This ensures RDG inserts the required RTV→SRV resource barrier
		// between Pass 1 (which writes IntermediateTexture as a render target) and this pass
		// (which reads it as a shader resource). Without this, the GPU may read stale/partial
		// data from IntermediateTexture, producing rectangular block artifacts.
		ERenderTargetLoadAction CompositeColorLoadAction = (DebugMode > 0) ? ERenderTargetLoadAction::EClear : ERenderTargetLoadAction::ELoad;
	FGaussianCompositePassParameters* Pass2Parameters = GraphBuilder.AllocParameters<FGaussianCompositePassParameters>();
	Pass2Parameters->IntermediateTexture = IntermediateTexture;
	Pass2Parameters->RenderTargets[0] = FRenderTargetBinding(ColorTexture, CompositeColorLoadAction);

	GraphBuilder.AddPass(
		RDG_EVENT_NAME("GaussianSplat_CompositeToSceneColor"),
		Pass2Parameters,
		ERDGPassFlags::Raster,
		[SceneView, IntermediateTexture](FRHICommandListImmediate& RHICmdList)
		{
			if (!SceneView) return;

			FRHITexture* IntermediateRHI = IntermediateTexture->GetRHI();
			if (!IntermediateRHI) return;

			FGaussianSplatRenderer::CompositeToSceneColor(
				RHICmdList, *SceneView, IntermediateRHI);
		}
	);
}

void FNanoGSModule::ShutdownModule()
{
	// Remove deferred init delegate
	if (PostEngineInitDelegateHandle.IsValid())
	{
#if UE_VERSION_OLDER_THAN(5, 8, 0)
		FCoreDelegates::OnPostEngineInit.Remove(PostEngineInitDelegateHandle);
#else
		FCoreDelegates::GetOnPostEngineInit().Remove(PostEngineInitDelegateHandle);
#endif
		PostEngineInitDelegateHandle.Reset();
	}

	// Unregister post-opaque render delegate
	if (PostOpaqueRenderDelegateHandle.IsValid())
	{
		GetRendererModuleRef().RemovePostOpaqueRenderDelegate(PostOpaqueRenderDelegateHandle);
		PostOpaqueRenderDelegateHandle.Reset();
	}

	// Release global accumulator GPU buffers from the render thread
	if (GlobalAccumulator.IsValid())
	{
		FGaussianGlobalAccumulator* RawAccumulator = GlobalAccumulator.Release();
		ENQUEUE_RENDER_COMMAND(ReleaseGlobalAccumulator)(
			[RawAccumulator](FRHICommandListImmediate& RHICmdList)
			{
				RawAccumulator->Release();
				delete RawAccumulator;
			});
	}

	// Clear the view extension
	ViewExtension.Reset();
}

FNanoGSModule& FNanoGSModule::Get()
{
	return FModuleManager::LoadModuleChecked<FNanoGSModule>("NanoGS");
}

bool FNanoGSModule::IsAvailable()
{
	return FModuleManager::Get().IsModuleLoaded("NanoGS");
}

#undef LOCTEXT_NAMESPACE

IMPLEMENT_MODULE(FNanoGSModule, NanoGS)

