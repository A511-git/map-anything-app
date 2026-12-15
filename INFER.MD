# Inference

`scripts/custom_scripts/calibrate_n_equirect_pano.py` cuts every equirectangular panorama in one folder into perspective faces, places those faces in the shared ARKit world from `jobdata.json`, and runs MapAnything on all of them in one call.

```text
python scripts/custom_scripts/calibrate_n_equirect_pano.py --input inp --output output
```

The scene is written directly into the `--output` folder. The input folder name is not added.

## Input

```text
inp/jobdata.json
inp/UwrTxNwMDP.jpg
inp/UwrTxNwMDP.npy
```

`jobdata.json` is a JSON array. Each photo stem is a `jobId`. The `.npy` beside it is metric radial depth on the same 2:1 equirect. Row 0 is the top. The photo and the depth may differ in size. Photos may be `.jpg`, `.jpeg`, `.png`, `.bmp`, or `.webp`.

| Field | Use |
|---|---|
| `arKitData.origin` | Camera position, meters. Required. |
| `magneticHeading` | Heading in degrees. Falls back to `arKitData.originHeading`, then `headingAtPlace`, then `heading`. |
| `scanChain.index` | Order the stations are written. Missing indexes sort last. |

Each face pose is `R_c2w = front_rotation(heading) @ R_local`, with `t = arKitData.origin`.

## Output

```text
output/pointcloud.ply
output/cameras.json
output/run.json
output/poses.json
output/map_intermediate/UwrTxNwMDP/UwrTxNwMDP_0.jpg
output/map_intermediate/UwrTxNwMDP/UwrTxNwMDP_0.npy
output/map_intermediate/UwrTxNwMDP/poses.json
output/moge_intermediate/UwrTxNwMDP/UwrTxNwMDP_0.jpg
output/moge_intermediate/UwrTxNwMDP/UwrTxNwMDP_0.npy
output/moge_intermediate/UwrTxNwMDP/poses.json
output/moge_intermediate/moge_face_scales.json
```

Default face count is 10 around the horizon, then the ceiling, then the floor. Face `0` looks at the station heading. The index goes up from there.

| File | What it is |
|---|---|
| `pointcloud.ply` | Colored cloud in meters. Default voxel size is 1 cm. |
| `cameras.json` | Every face, in one shared view-0 world: image name, model pose, intrinsics, metric scale. |
| `run.json` | Checkpoint, device, and flags for that run. |
| `map_intermediate/{station}/{station}_{id}.npy` | MapAnything network Z depth for that face. |
| `moge_intermediate/{station}/{station}_{id}.npy` | Split depth, scaled per face to the MapAnything depth. The image and `poses.json` match `map_intermediate`. |
| `moge_intermediate/moge_face_scales.json` | Per-face scale. `stations.*.medianScale` is only the median of those scales. It is not applied. |
| `poses.json` | A copy of `cameras.json` at the scene root. Each station folder also has its own `poses.json`. |

All stations share that one world. `cameras.json` is the full set. Each `poses.json` is only that station's rows, with the same `cameraToWorld` values. The point cloud uses this frame too.

View 0 is face `0` of the station whose id sorts first. It is not scan-chain index 0. Ids sort A to Z, case-insensitive, and a number inside an id compares as an integer, so `station2` comes before `station10`. That camera sits near the origin. Scan order only controls the order the station folders are written.

## CLI

| Flag | Default | Meaning |
|---|---|---|
| `--input`, `-i` | required | Input folder. A path with spaces can be several words. |
| `--output`, `-o` | `output` | Output folder. Results are written directly into this folder. |
| `--num_faces` | `10` | Horizon views. Ceiling and floor are added after these. Minimum 2. |
| `--face_size` | `1024` | Width and height of each square face. Minimum 2. |
| `--fov` | `90` | Horizontal and vertical field of view in degrees. Must be greater than 0 and less than 180. The face image, the depth, and K all use this value. |
| `--voxel_size` | `0.01` | Voxel grid in meters. |
| `--dense` | off | Keep every point. Skips the voxel grid. |
| `--max_depth` | `50` | Drop points farther than this, in meters. |
| `--minibatch_size` | `1` | Faces per dense-head pass. |
| `--dino_batch` | all views at once | Images per DINOv2 forward. Must be at least 1. The multi-view transformer still sees every face. |
| `--ignore_calibration_inputs` | off | Do not pass K. |
| `--ignore_depth_inputs` | off | Do not pass the face depth. |
| `--ignore_pose_inputs` | off | Do not pass the face poses. |
| `--ignore_depth_scale_inputs` | off | Do not tell the model the depth is metric. |
| `--ignore_pose_scale_inputs` | off | Do not tell the model the poses are metric. |
| `--apache` | off | Use `facebook/map-anything-apache` instead of `facebook/map-anything`. |
| `--checkpoint_dir` | `<repo>/checkpoints` | Local weight folder. A checkpoint already there is loaded with no Hugging Face call. It is downloaded once when it is missing. |
| `--device` | auto | `cuda` or `cpu`. |

```text
python scripts/custom_scripts/calibrate_n_equirect_pano.py ^
    --input C:\scans\inp ^
    --output C:\scans\output ^
    --fov 70 ^
    --dino_batch 4
```

## Docker

The image follows the same shape as the MoGe app: a CUDA PyTorch venv, `app.py` as the entrypoint, and Compose mounts for weights and data. The host driver must report CUDA 13.0 or newer. Put the input folder at `data/input` (`jobdata.json` plus the panorama pairs). Results are written to `data/output`. Weights are loaded from `checkpoints` when they are already there.

`app.py` turns these environment variables into flags. A flag already on the command line wins.

| Env | Flag | Default | Role |
|---|---|---|---|
| `MAP_INPUT` | `--input` | `/data/input` | Input folder. |
| `MAP_OUTPUT` | `--output` | `/data/output` | Output folder. |
| `CHECKPOINT_DIR` | `--checkpoint_dir` | `/checkpoints` | Weight folder. An existing checkpoint is loaded locally. |
| `MAP_DEVICE` | `--device` | `cuda` | GPU. SM75 runs fp16. SM80 and newer run bf16. |
| `MAP_FOV` | `--fov` | `90` | Face field of view. Image, depth, and K all use it. |
| `MAP_NUM_FACES` | `--num_faces` | `10` | Horizon faces. Ceiling and floor follow. |
| `MAP_FACE_SIZE` | `--face_size` | `1024` | Square face side in pixels. |
| `MAP_DINO_BATCH` | `--dino_batch` | `all` | `all` encodes every face in one DINOv2 forward. A number chunks them. |
| `MAP_MINIBATCH_SIZE` | `--minibatch_size` | `1` | Faces per dense-head pass. |
| `MAP_VOXEL_SIZE` | `--voxel_size` | `0.01` | Cloud grid in meters. |
| `MAP_MAX_DEPTH` | `--max_depth` | `50` | Drop points farther than this, in meters. |
| `MAP_IGNORE_CALIBRATION` | `--ignore_calibration_inputs` | `false` | `true` skips K. |
| `MAP_IGNORE_DEPTH` | `--ignore_depth_inputs` | `false` | `true` skips the face depth. |
| `MAP_IGNORE_POSE` | `--ignore_pose_inputs` | `false` | `true` skips cameraToWorld. |
| `MAP_IGNORE_DEPTH_SCALE` | `--ignore_depth_scale_inputs` | `false` | `true` does not mark depth as metric. |
| `MAP_IGNORE_POSE_SCALE` | `--ignore_pose_scale_inputs` | `false` | `true` does not mark poses as metric. |

`false`, `0`, `no`, and `off` leave an ignore flag unset. `true`, `1`, `yes`, and `on` add it.

```text
docker compose build
docker compose run --rm mapanything-cli
```

A flag on the command replaces the env value:

```text
docker compose run --rm mapanything-cli --fov 70 --dino_batch 8
```
