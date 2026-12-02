#include "4DGSPreviewGameMode.h"
#include "4DGSPlayerActor.h"
#include "Components/SphereComponent.h"
#include "EngineUtils.h"
#include "GameFramework/Controller.h"
#include "GameFramework/FloatingPawnMovement.h"
#include "GameFramework/Pawn.h"

A4DGSFreeCameraPawn::A4DGSFreeCameraPawn()
{
    GetCollisionComponent()->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    if (UFloatingPawnMovement* Movement = Cast<UFloatingPawnMovement>(GetMovementComponent()))
    {
        Movement->MaxSpeed = 1200.0f;
    }
}

A4DGSPreviewGameMode::A4DGSPreviewGameMode()
{
    DefaultPawnClass = A4DGSFreeCameraPawn::StaticClass();
}

void A4DGSPreviewGameMode::RestartPlayer(AController* NewPlayer)
{
    Super::RestartPlayer(NewPlayer);
    if (bAlignPlayerToDefaultCamera && NewPlayer)
    {
        AlignControllerToDefaultCamera(NewPlayer);
    }
}

bool A4DGSPreviewGameMode::AlignControllerToDefaultCamera(AController* Controller) const
{
    if (!Controller || !GetWorld())
    {
        return false;
    }

    A4DGSPlayerActor* TargetActor = nullptr;
    for (TActorIterator<A4DGSPlayerActor> It(GetWorld()); It; ++It)
    {
        if (IsValid(*It))
        {
            TargetActor = *It;
            break;
        }
    }
    if (!TargetActor)
    {
        return false;
    }

    const FTransform CamWorld = TargetActor->GetDefaultCameraWorldTransform();
    const FVector CamLoc = CamWorld.GetLocation();
    const FRotator RawRot = CamWorld.GetRotation().Rotator();
    // Keep horizon level (Roll = 0) so desktop/VR camera navigation never feels tilted.
    const FRotator CamRot(RawRot.Pitch, RawRot.Yaw, 0.0f);

    if (APawn* Pawn = Controller->GetPawn())
    {
        Pawn->SetActorLocationAndRotation(CamLoc, CamRot, false, nullptr, ETeleportType::TeleportPhysics);
    }
    Controller->SetControlRotation(CamRot);
    return true;
}
