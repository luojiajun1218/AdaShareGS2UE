#pragma once

#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "GameFramework/SpectatorPawn.h"
#include "4DGSPreviewGameMode.generated.h"

/** Unobstructed flying camera for previewing AdaShareGS 4DGS content. */
UCLASS()
class ADASHAREGSPLAYER_API A4DGSFreeCameraPawn : public ASpectatorPawn
{
    GENERATED_BODY()
public:
    A4DGSFreeCameraPawn();
};

/** Game mode for AdaShareGS preview maps: automatically spawns the player camera at the 4DGS default camera pose. */
UCLASS()
class ADASHAREGSPLAYER_API A4DGSPreviewGameMode : public AGameModeBase
{
    GENERATED_BODY()
public:
    A4DGSPreviewGameMode();

    virtual void RestartPlayer(AController* NewPlayer) override;

    /** Automatically place the player's starting viewpoint at the active 4DGSPlayerActor's default camera pose. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="AdaShareGS|Camera")
    bool bAlignPlayerToDefaultCamera = true;

    /** Align a controller and its pawn to the active 4DGSPlayerActor's default camera viewpoint. */
    UFUNCTION(BlueprintCallable, Category="AdaShareGS|Camera")
    bool AlignControllerToDefaultCamera(AController* Controller) const;
};
