"""Fixed Scene 1 split and downstream action protocols."""
from dataclasses import dataclass

ACTION = {
    1: ("搬重物", "carrying a heavy object with both hands"),
    2: ("拖地", "mopping the floor"),
    8: ("戴帽子", "putting a hat on their head"),
    11: ("梳头", "combing their hair"),
    23: ("自重深蹲", "doing a bodyweight squat"),
    29: ("开合跳", "doing jumping jacks"),
    31: ("挥手", "waving one hand"),
    32: ("鼓掌", "clapping their hands"),
    36: ("坐下", "sitting down on a chair"),
    37: ("站起", "standing up from a chair"),
    39: ("走路", "walking across the room"),
    45: ("跺脚", "stamping one foot on the floor"),
}
LABELS = tuple(ACTION)
SPLIT_SUBJECTS = {
    "train": tuple(range(1, 7)),
    "validation": (7, 8),
    "test": (9, 10, 11),
}
BATCHES = ((31, 32, 36, 39, 1, 11), (23, 29, 8), (37, 45, 2))
FOLDS = ((8, 29, 37), (2, 32, 45), (1, 23, 36), (11, 31, 39))
SEEDS = (11, 23, 37)
TRIALS = tuple(range(1, 21))
VIDEO_TRIALS = tuple(range(1, 11))
RFID_VERSION = "https://www.kaggle.com/datasets/xrfdataset/xrf55/versions/3"
RGB_DATASET = "https://www.kaggle.com/datasets/airslab2020/xrf55-rgb-depth-ir"
RANGES_API = "https://www.kaggle.com/api/v1/datasets/download/"
RFID_RELEASE = "xrfdataset/xrf55?datasetVersionNumber=3"
RGB_RELEASE = "airslab2020/xrf55-rgb-depth-ir"
PAPER = "https://doi.org/10.1145/3643543"

@dataclass(frozen=True, order=True)
class Sample:
    subject: int
    action: int
    trial: int

    @property
    def key(self):
        return f"{self.subject:02d}_{self.action:02d}_{self.trial:02d}"


# Scene 1 participants with complete, public RGB trials in the reported run.
RGB_SUBJECTS = (1, 3, 4, 5, 6)
BROWSER_LABELS = (23, 29, 31, 32, 36, 37, 39, 45)
DEMO_TRIALS = (1, 11)


def rfid_samples():
    return [Sample(subject, label, trial)
            for people in SPLIT_SUBJECTS.values() for subject in people
            for label in LABELS for trial in TRIALS]


def rgb_samples():
    return [Sample(subject, label, trial)
            for subject in RGB_SUBJECTS for label in LABELS for trial in VIDEO_TRIALS]


def check_video_keys(keys):
    expected = {sample.key for sample in rgb_samples()}
    actual = set(keys)
    if len(keys) != len(expected) or actual != expected:
        raise ValueError(f"Expected exactly {len(expected)} paired videos. "
                         f"Missing {sorted(expected - actual)[:3]}, unexpected {sorted(actual - expected)[:3]}.")
