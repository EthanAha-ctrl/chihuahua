"""Which joints of each source skeleton play which part on the robot.

A source skeleton is reduced to the same small set of points for every dataset: the centre of
the hind quarters and of the fore quarters, a left-to-right pair for each, three points down
every leg, and the head. The retargeting works on those points only, so a new dataset needs a
new table here and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass

LEGS = ("rear_left", "rear_right", "front_left", "front_right")


@dataclass(frozen=True)
class LegJoints:
    """Source joints of one leg, from the body outward."""

    knee: str    # stifle on a hind leg, elbow on a fore leg
    ankle: str   # hock on a hind leg, wrist on a fore leg
    foot: str    # the point that meets the ground


@dataclass(frozen=True)
class SkeletonMap:
    dataset: str
    metres_per_unit: float
    # The centre of each end of the trunk is the mean of these joints. With a left and a right
    # hip joint it is the midpoint between them; a skeleton without hip joints names one point.
    rear_centre: tuple[str, ...]
    front_centre: tuple[str, ...]
    # A left and a right joint whose difference points to the animal's left.
    rear_left_right: tuple[str, str]
    front_left_right: tuple[str, str]
    legs: dict[str, LegJoints]
    head: tuple[str, ...]
    # Height of the trunk centre above the ground when the animal stands, as a fraction of the
    # length of the leg chain centre-knee-ankle-foot. Measured on standing and walking frames of
    # the dataset; it is what turns a skeleton's limb lengths into its standing height.
    rear_standing_ratio: float
    front_standing_ratio: float
    # Odd window of the moving average applied to the source points; 1 leaves them as recorded.
    smoothing_window: int = 1

    def joint_names(self) -> tuple[str, ...]:
        names = [*self.rear_centre, *self.front_centre, *self.rear_left_right, *self.front_left_right, *self.head]
        for leg in LEGS:
            joints = self.legs[leg]
            names.extend((joints.knee, joints.ankle, joints.foot))
        return tuple(dict.fromkeys(names))


# MANN (Zhang et al. 2018) and the dog side of DogML share one 27-joint skeleton; d1 gives both
# the BVH joint names. The fore leg hangs from the shoulder joint ("Arm"); the scapula above it
# has no counterpart on the robot. Standing ratios: hip joints at 0.380 m over a 0.448 m chain,
# shoulder joints at 0.344 m over 0.402 m, clip D1_007_KAN01_001 from frame 200 on.
_BVH_DOG = dict(
    rear_centre=("LeftUpLeg", "RightUpLeg"),
    front_centre=("LeftArm", "RightArm"),
    rear_left_right=("LeftUpLeg", "RightUpLeg"),
    front_left_right=("LeftArm", "RightArm"),
    legs={
        "rear_left": LegJoints("LeftLeg", "LeftFoot", "LeftFootSite"),
        "rear_right": LegJoints("RightLeg", "RightFoot", "RightFootSite"),
        "front_left": LegJoints("LeftForeArm", "LeftHand", "LeftHandSite"),
        "front_right": LegJoints("RightForeArm", "RightHand", "RightHandSite"),
    },
    head=("Head",),
    rear_standing_ratio=0.848,
    front_standing_ratio=0.856,
)

MANN = SkeletonMap(dataset="mann", metres_per_unit=0.01, **_BVH_DOG)
DOGML = SkeletonMap(dataset="dogml", metres_per_unit=1.0, **_BVH_DOG)

# InterPet4D: 20 keypoints fitted to video, with a confidence each. There are no hip or shoulder
# joints; the tail base and the withers stand in for the two ends of the trunk, and the pairs
# the dataset calls knees give the left-to-right direction. Its "knee" is the middle joint of a
# leg and its "elbow" the joint above the paw. Standing ratios: tail base 0.388 m above the paws
# over a 0.405 m chain, withers 0.412 m over 0.431 m, clip interpet_dog02_p05_take04_ego_001.
INTERPET4D = SkeletonMap(
    dataset="interpet4d",
    metres_per_unit=1.0,
    rear_centre=("TailBase",),
    front_centre=("Withers",),
    rear_left_right=("L_B_Knee", "R_B_Knee"),
    front_left_right=("L_F_Knee", "R_F_Knee"),
    legs={
        "rear_left": LegJoints("L_B_Knee", "L_B_Elbow", "L_B_Paw"),
        "rear_right": LegJoints("R_B_Knee", "R_B_Elbow", "R_B_Paw"),
        "front_left": LegJoints("L_F_Knee", "L_F_Elbow", "L_F_Paw"),
        "front_right": LegJoints("R_F_Knee", "R_F_Elbow", "R_F_Paw"),
    },
    head=("Nose",),
    rear_standing_ratio=0.96,
    front_standing_ratio=0.96,
    smoothing_window=5,
)

SKELETONS = {item.dataset: item for item in (MANN, DOGML, INTERPET4D)}
