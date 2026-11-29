# Colab persistence recommendation

The ten final neural-generator runs can take a long time. For a robust run, place this repository inside Google Drive and execute it from that mounted folder so completed model/release files survive a runtime disconnect. The training stage writes one hash-verified JSON record after every completed model/seed and will skip a run on restart only when the existing model and synthetic-release hashes verify against the same training-data and configuration hashes.
