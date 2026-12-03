# Historical experiment records

These files preserve the configuration, paths, protocol identifiers, and source checksums recorded by the original experiments. They are reference records rather than complete training directories.

The upload layout now stores shared assets under `utils/`. Paths inside historical records still describe the original workspace layout and must not be used as the new run configuration. The active configurations are the four `verl_npu/proposer*/rsi_vlm.json` files. New relative path fields are resolved against the repository root.

The records were not rewritten when the shared dependency directory was renamed. The current source and asset checksums are listed in `../metadata/file_manifest.json` and `../SHA256SUMS`.
