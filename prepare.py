import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

OUT = Path("reproduction")
GROUPS = ("train", "validation", "test")
COUNTS = [344, 85, 71]
ACTIONS = ["Sculpture", "Musical Instrument", "Religious Artifact", "Craft"]

def split_users(data, supplied):
    sizes = data.groupby("User_ID").size()
    if supplied:
        groups = json.loads(Path(supplied).read_text())
    else:
        rng = np.random.default_rng(42)
        for _ in range(100000):
            ids = rng.permutation(sizes.index)
            parts = np.split(ids, [69, 84])
            if [sizes.loc[p].sum() for p in parts] == COUNTS:
                groups = dict(zip(GROUPS, [p.tolist() for p in parts]))
                break
        else:
            raise RuntimeError("No partition satisfying the published sizes")
    ids = [u for name in GROUPS for u in groups[name]]
    assert len(ids) == len(set(ids)) == 99 and set(ids) == set(sizes.index)
    assert [len(groups[n]) for n in GROUPS] == [69, 15, 15]
    assert [sizes.loc[groups[n]].sum() for n in GROUPS] == COUNTS
    return groups

def prepare(source, supplied):
    OUT.mkdir(exist_ok=True)
    if Path(source).suffix.lower() == ".csv":
        raw = Path(source).read_bytes()
    else:
        with zipfile.ZipFile(source) as archive:
            raw = archive.read("cultural_heritage_dataset.csv")
    from io import BytesIO
    data = pd.read_csv(BytesIO(raw))
    assert data.shape == (500, 23) and not data.isna().any().any()
    assert (data.Target_Column == data.User_Interaction_Type.eq("View")).all()
    groups = split_users(data, supplied)
    (OUT / "users.json").write_text(json.dumps(groups, indent=2))
    data["row"] = data.index
    data["time"] = pd.to_datetime(data.User_Interaction_Timestamp)
    data = data.sort_values(["User_ID", "time", "row"]).reset_index(drop=True)
    data["split"] = data.User_ID.map({u: n for n, users in groups.items() for u in users})
    train = data[data.split == "train"]
    text = TfidfVectorizer().fit(train.Site_Cultural_Importance)
    def vectors(frame):
        return text.transform(frame.Site_Cultural_Importance).toarray()
    pca = PCA(n_components=1, svd_solver="full").fit(vectors(train))
    sensor = train.groupby("IoT_Sensor_Type").Sensor_Reading
    means, scales = sensor.mean(), sensor.std(ddof=0)
    joblib.dump((text, pca, means, scales), OUT / "preprocessing.joblib")
    data["semantic"] = pca.transform(vectors(data)).ravel()
    data["environment"] = (data.Sensor_Reading - data.IoT_Sensor_Type.map(means)) / data.IoT_Sensor_Type.map(scales)
    data["hour"] = data.time.dt.hour / 23
    data["duration"] = (data.Interaction_Duration - 1) / 14
    data["feedback"] = data.User_Feedback.map({"Liked": 1, "Neutral": 0, "Not Interested": -1})
    trajectories = data.groupby("User_ID", sort=False)
    data[["prev_duration", "prev_feedback"]] = trajectories[["duration", "feedback"]].shift().fillna(0)
    data["reward"] = (.41*data.feedback + .33*data.Target_Column + .26*data.duration).clip(-1, 1)
    data["action"] = data.Artifact_Type.map({a:i for i,a in enumerate(ACTIONS)})
    data["next_row"] = trajectories.row.shift(-1).fillna(-1).astype(int)
    columns = ["row","User_ID","time","split","semantic","environment","hour","prev_duration","prev_feedback","action","reward","next_row"]
    assert not data[columns].isna().any().any()
    data[columns].to_csv(OUT / "transitions.csv", index=False)
    manifest = {"csv_sha256": hashlib.sha256(raw).hexdigest(), "actions": ACTIONS,
                "users_supplied": bool(supplied), "timestamp_ties_extra_rows": int(data.duplicated(["User_ID","time"]).sum())}
    (OUT / "data.json").write_text(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", default="cultural_heritage_dataset.csv", help="Dataset ZIP or CSV path")
    parser.add_argument("--users", help="Original JSON with train, validation and test User_ID lists")
    args = parser.parse_args()
    prepare(args.zip, args.users)
