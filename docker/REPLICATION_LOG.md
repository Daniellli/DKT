---
venue: ICRA
year: 2026
repo: Daniellli__DKT
url: https://github.com/Daniellli/DKT
commit: e148f2f
paper: "Diffusion Knows Transparency: Repurposing Video Diffusion for Transparent Object Depth and Normal Estimation"
languages: Python
ros: none
upstream_docker: none
replication_files: "Dockerfile, docker/ (fetch_data.sh, run_demo.py, make_prompt_embedding.py, prompt_embedding.safetensors, .gitattributes)"
base_image: python:3.10-slim-bookworm
gpu_required: yes (about 8 GB of GPU memory)
data: "downloaded: DKT-Depth-1-3B-v1.1 LoRA (2.8 GB), Wan2.1-Fun-1.3B-Control (3.1 GB), Wan VAE (0.5 GB), 24 sequences of the authors' TransPhy3D (3.5 GB); 8-bit umT5 encoder once (5.0 GB)"
demo: "runs the released 1.3B model on 24 TransPhy3D sequences (2880 frames) and compares the depth errors with the TransPhy3D-Test columns of Table I"
run_command: "docker build -t dkt:demo . && docker/fetch_data.sh <data> && docker run --rm --gpus all --memory=24g --user $(id -u):$(id -g) -e HOME=/tmp -v <data>:/data dkt:demo"
result: partial
result_detail: "1.3B model on 12 TransPhy3D-Test sequences, own metric code: REL 4.06 %, d1.05 80.6, d1.10 91.1, d1.25 98.0, RMSE 38 cm (paper, 14B model: 2.96, 87.2, 97.1, 98.6, 19.5 cm); FAIL against the criterion fixed before the runs (d1.10 91.1 < 92, RMSE 38 > 19.5); 9 table-top sequences REL 2.36 %, 3 cabinet sequences 9.16 %; ClearPose, the only accuracy table with the 1.3B model, is no longer downloadable"
fixes: "constant prompt embeddings instead of the 11 GB text encoder; CLIP and MoGe weights not loaded (unused for depth); MoGe pinned to its commit of November 2025; other packages pinned; metric code written (none released); LFS example fetched separately"
image_size: 7.1 GB
build_minutes: 30
work_minutes: 200
date: "2026-12-26"
---

## Summary

DKT turns the Wan2.1 video diffusion model into a depth estimator for transparent and reflective objects, with LoRA weights trained on synthetic
video. The repository has inference code only. We ran the released 1.3B depth model, through the authors' own pipeline and default settings, on
24 sequences of their TransPhy3D dataset and measured the depth error with our own metric code, because theirs is not released.

The model works well: glasses and bottles come out as solid, smooth objects, steady over the whole orbit. On 12 sequences of `test/` the mean
relative error is 4.06 % and 80.6 % of the pixels are within 5 %, against 2.96 % and 87.2 % in Table I, which is the larger 14B model.
The demo prints **FAIL**: two of the five limits written before the first run are not met (d1.10 is 91.1 instead of 92 or more, RMSE is 38 cm instead of
19.5 or less). The 9 table-top scenes are better than the paper's average (2.36 %); the 3 scenes inside a cabinet are much worse (9.16 %).

The result is *partial*: own metrics, a different model size from the row compared, a subset of the sequences, and a failed criterion.

## Repository

- HEAD e148f2f, Apache-2.0, one branch, no Docker files. 5 closed issues and pull requests, none open.
- `dkt/pipelines/pipelines.py`: `DKTPipeline`, 832x480, 5 denoising steps, windows of 21 latent frames with overlap 3, seed 1. The output is an 8-bit disparity.
- `tools/eval_utils.py` has the alignment (one scale and shift, in disparity) but no metrics, dataset loader or evaluation script. In issue 4 the
  authors say that they use the whole ClearPose test set; there are no instructions.
- **Which model.** Table I is the 14B model: its ClearPose numbers equal the 14B row of Table III. The paper gives accuracy for the 1.3B model only on ClearPose
  (Table III). The 14B models are too large for this replication and were skipped.
- **v1.1.** The released 1.3B weights are called v1.1 and were uploaded on 2025-12-28, one day before the arXiv version. The earlier `DKT-Depth-1-3B` is not public
  (the API answers "Invalid username or password"; issue 2). The file name (TransPhy3D, ClearGrasp, HISS, DREDS, 1.3B, 70K, LoRA) matches the
  training described in the paper, but no page says what changed or whether the tables used v1.1.

## Steps

1. **Data available.**
   - ClearPose: the Dropbox link in its README is dead (a Dropbox error page; issue 14 of ClearPose, open since August 2026, reports it as deleted). This is the
     only dataset with paper numbers for the 1.3B model.
   - DREDS-STD: the files exist (44.5 GB and 8.2 GB, each a single tar.gz) but the server gave 13 and 105 kB/s in two trials, about 22 hours for the smaller one. Not used.
   - TransPhy3D: public. `test/` has 131 sequences (18.8 GB): 99 `0826_*` (objects on a table) and 32 `0827_table_with_robot_*` (objects in a cabinet).
     `parametric_train/test` has 28 sequences (4.1 GB). The dataset card calls `test/` "TransPhy3D-Test"; the paper says 28 scenes, the size of the other folder.
     We used 12 sequences of each, evenly spread and chosen before any run.
2. **Criterion**, written before the first run and not changed: on the 12 `test/` sequences, REL <= 4.5 %, d1.05 >= 75, d1.10 >= 92, d1.25 >= 96, RMSE <= 19.5 cm.
   Depth between 0.3 and 1.5 m counts (the paper states this range for ClearPose; for TransPhy3D it is our assumption).
3. **Evaluator check** with the ground truth as prediction: exact disparity gives zero error; 8-bit disparity resized as in the pipeline gives REL 0.4 % and
   RMSE 0.6 to 0.7 cm in the 0.3-1.5 m range, but 3.4 % and 110 to 118 cm over all depths (the background is 20 m away). So the paper's RMSE of 19.5 cm cannot come from
   all depths with this 8-bit output.
4. **Text encoder.** DKT always uses the prompt "depth" and an empty negative prompt, yet loads an 11.4 GB encoder. We computed the two embeddings once with the
   repository's own encoder class and an 8-bit copy of the weights (**stand-in**; six tensors compared with the original file differ by 0.2 to 0.7 %).
   Replacing the embedding by one with 5 % random noise changes the disparity by 0.0008 (range 0 to 1) and REL from 1.78 to 1.80 %; even an
   empty prompt gives 1.80 % (`extra2.log`, one sequence). So the 8-bit copy does not matter here.
5. **Not loaded:** the CLIP encoder (4.8 GB; its unit is commented out in the pipeline) and MoGe-2 (used only for point clouds). Download 15 GB instead of about 24 GB plus data.
6. **Build.** `requirements.txt` installs the current main branch of MoGe, now MoGe-3; we pinned the commit of November 2025. Torch 2.6 with CUDA 11.8.
   See "Installation today" below.
7. **Runs** in batches of 2 to 6 sequences on a shared GPU. Three starts ended with "CUDA out of memory" because another job began at the same moment; they were
   repeated. After the first sequences we added the row "clipped" (step 8); the criterion and the first row stayed as they were.
8. **RMSE.** It is decided by a few pixels at object and table borders, near in the ground truth and predicted as far background: the worst 1 % of the pixels
   make 80 % (`test/`) and 99 % (parametric) of the squared error. DepthCrafter's evaluation, whose practice the paper follows, clips the prediction to a maximum
   depth and averages over frames. With that and a limit of 1.5 m, RMSE is 5.2 cm; with its default limit of 70 m it is 15.8 cm. The paper does not state its limit.
9. **Black frame in the data:** frame 30 of all 28 parametric sequences is black in RGB and has no depth (checked in every file of `parametric_train/test`). The 12 `test/`
   sequences used have no such frame. We left it out. The camera pose stored for this frame has the default orientation (looking straight down) while the
   neighbours look at the object. The camera turns 3 degrees per frame, so frame 30 is at 90 degrees: perhaps a special case of the look-at rotation. The dataset card and
   `load_demo.py` do not mention it. It concerns the dataset, not this repository.

## Result

Mean over sequences (`final_eval.log`):

| | REL % | RMSE cm | d1.05 | d1.10 | d1.25 |
| --- | --- | --- | --- | --- | --- |
| Paper, Table I, TransPhy3D-Test, **14B** | 2.96 | 19.50 | 87.17 | 97.09 | 98.56 |
| Paper, best other method (DepthCrafter) [1] | 11.32 | 12.34 | 31.92 | 55.46 | 88.59 |
| **Ours, 1.3B, `test/` (12), 0.3-1.5 m** | 4.06 | 37.95 | 80.61 | 91.10 | 97.97 |
| Limit fixed before the runs | 4.5 | 19.5 | 75 | 92 | 96 |
| of these: 9 table-top scenes | 2.36 | 47.47 | 95.23 | 98.78 | 99.48 |
| of these: 3 cabinet scenes | 9.16 | 9.40 | 36.74 | 68.06 | 93.44 |
| Same 12, clipped at 1.5 m, mean over frames | 3.63 | 5.22 | 80.56 | 90.99 | 97.99 |
| Same 12, all depths | 7.12 | 180.80 | 57.93 | 79.74 | 94.54 |
| Same 12, constant depth (baseline) | 18.27 | 16.50 | 15.27 | 29.68 | 68.32 |
| Ours, parametric (12 of 28), 0.3-1.5 m | 3.20 | 90.37 | 93.18 | 98.48 | 99.35 |
| Same, 0.3-5 m (looked at afterwards) | 3.34 | 19.45 | 85.91 | 97.54 | 99.12 |

[1] In Table I the TransPhy3D-Test numbers of DepthCrafter are identical to its ClearPose numbers in all five columns, so one of the two is probably a copying error.

```
time per frame 780 ms (paper 167, on an L20); peak GPU memory 7.30 GB (paper 11.19)
[demo] limits on test, 0.3-1.5 m: REL <= 4.5, RMSE <= 19.5, d1.05 >= 75, d1.10 >= 92, d1.25 >= 96
[demo] RESULT: FAIL
```

- In the cabinet scenes the shape is right but the disparity is bent: a scale and shift fitted to single frames differ (2.8 to 4.3 for the scale in one sequence), and even
  then six sampled frames of that sequence keep 6 to 11 % error.
- The parametric set with a depth range of 0.3 to 5 m comes close to the paper's row: within 0.6 points (or cm) in four columns and 1.3 points for d1.05. We found this after the
  runs, by trying ranges, so it is a hint about the paper's protocol and not a confirmation. **Everything that was tried:**
  the ranges 0.3 to 1.5, 3, 5 and 10 m and all depths, on both sets; and, with 0.3 to 1.5 m, the prediction clipped at 1.5, 10, 70 and 1000 m, and a scale and shift per frame.

  | 12 sequences each | REL % | RMSE cm | d1.05 | d1.10 | d1.25 |
  | --- | --- | --- | --- | --- | --- |
  | parametric, 0.3-1.5 m | 3.20 | 90.37 | 93.18 | 98.48 | 99.35 |
  | parametric, 0.3-3 m | 3.20 | 16.68 | 88.02 | 97.68 | 99.23 |
  | parametric, 0.3-5 m | 3.34 | 19.45 | 85.91 | 97.54 | 99.12 |
  | parametric, 0.3-10 m | 3.70 | 34.05 | 81.47 | 95.98 | 98.93 |
  | parametric, all depths | 5.62 | 148.87 | 65.31 | 85.31 | 96.62 |
  | test, 0.3-3 m | 4.61 | 14.30 | 74.39 | 88.30 | 97.66 |
  | test, 0.3-5 m | 4.99 | 20.37 | 69.53 | 89.97 | 97.27 |
  | test, 0.3-10 m | 5.11 | 30.96 | 69.24 | 89.25 | 97.20 |
- The README example (`examples/1.mp4`, 129 frames of a real desk with jars and a bottle) gives clean depth; there is no ground truth for it.
- One sequence was run three times: the same numbers each time, and the two predictions compared bit by bit are identical.
- Time is only indicative: the GPU was shared, and the container had 2 CPUs.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/Daniellli__DKT.git
cd Daniellli__DKT
docker build -t dkt:demo .
docker/fetch_data.sh <data>                 # 10 GB, resumable
docker run --rm --gpus all --memory=24g --user "$(id -u):$(id -g)" -e HOME=/tmp -v <data>:/data dkt:demo
```

`-e LIMIT=1` runs one sequence of each set (about 4 minutes) and ends with "sample, no verdict": only the 12 `test/` sequences answer the criterion; `-e REUSE=1` continues an interrupted run. `SET_TEST` and `SET_PARAM` of `fetch_data.sh` choose other
sequences. Depth videos, predictions and `report.json` are written to `<data>/out`. The prompt embeddings are included; `docker/make_prompt_embedding.py` makes them again (5 GB).
The file is stored as a normal Git file, not in Git LFS (`docker/.gitattributes`).

## Limitations / notes

- Run here with `--cpus=2 --memory=24g` (the later tests with `--cpus=3 --memory=24g`).
- Stand-ins: the metric code, the depth range for TransPhy3D, and the 8-bit text encoder.
- Not done: ClearPose (link dead), DREDS-STD (server too slow), the 14B depth and normal models (too large), the grasping experiments (robot), 119 of the 131 `test/` sequences.
- Does the paper's TransPhy3D-Test include the cabinet scenes? Not known; it decides whether our average should be compared with the paper's.
- There is no practical CPU path.

## Installation today (checked 2026-12-26)

The repository was not changed; three packages around it were.

- **MoGe-2 weights moved.** `load_moge_model` loads `Ruicheng/moge-2-vitl-normal`. On 2026-12-11 its owner moved the weights to `microsoft/moge-2-vitl-normal`.
  The released function now ends with `EntryNotFoundError: 404`, and because `DKTPipeline()` always calls it for a depth model, `demo.py` and `app.py` cannot start on a computer
  without an old copy of the file. With the new name, the function and the point clouds (`prediction2pc_v2`, 3 frames, CPU, single precision, our saved depth) work. The licence of
  these weights is now CC BY-NC-SA 4.0 (non-commercial). Our demo does not load MoGe.
- **MoGe main branch.** MoGe 3.0.0 needs `gradio>=6.0`, and `gradio_litmodel3d` needs `gradio<5.0`, so `requirements.txt` has no solution (`uv pip compile`, Python 3.10
  and 3.12; `pip` itself did not finish in 10 minutes of trying older versions). The code does work with it: installed without its dependencies, MoGe 3.0.0 still has `moge.model.v2`,
  the import works, and the point clouds are identical to those of the pinned commit.
- **Gradio.** With MoGe pinned there is a solution, but it takes huggingface_hub 2.8, and Gradio 4.44.1 cannot be imported with it (`HfFolder`). With `huggingface_hub<1` the import
  works, and a page still fails with Starlette 1.7. With `starlette<1` too, a small test page with the elements of `app.py` (video, 3D model, slider, button) opens. We did
  not start the complete `app.py`.
- `import dkt.pipelines.pipelines` works with transformers 5.20.2, huggingface_hub 2.8.0 and numpy 2.2.6 (with torch 2.6).

## The 16 other parametric sequences

The range of 0.3 to 5 m was found by trying, so we tested it on data that played no part in the choice: the 16 sequences of `parametric_train/test` not used before
(2 4 5 7 9 11 12 14 15 17 19 20 22 24 26 28). The rule was written before they were downloaded: with 0.3 to 5 m, the mean of the 16 agrees with the paper's row
if REL is within 0.5 points, RMSE within 3 cm, d1.05 within 2.5, d1.10 and d1.25 within 1 point. Same model, settings and metric code.

| 0.3-5 m | REL % | RMSE cm | d1.05 | d1.10 | d1.25 |
| --- | --- | --- | --- | --- | --- |
| Paper, Table I, 14B | 2.96 | 19.50 | 87.17 | 97.09 | 98.56 |
| 16 new sequences | 3.40 | 20.39 | 84.94 | 97.53 | 99.12 |
| all 28 sequences | 3.37 | 19.99 | 85.36 | 97.53 | 99.12 |

All five conditions are met. The other ranges, for the 16 new sequences: 0.3-1.5 m gives 3.42 / 137.67 / 93.45 / 98.56 / 99.38, 0.3-3 m gives 3.22 / 17.76 / 87.83 / 97.22 / 99.26, and 0.3-10 m
gives 3.72 / 34.35 / 81.03 / 96.09 / 98.92. By the same rule 0.3-3 m would agree too, so the data do not single out one range. This is **not a confirmation**: the row
is the 14B model and ours is the 1.3B, and only the authors know the sequences and the range. The result of this replication (partial) and the criterion on `test/` do not change.
Three starts ended with "CUDA out of memory" (another job on the shared GPU) and were repeated; finished sequences were kept.

## Licences

- LoRA weights of DKT, TransPhy3D, Wan2.1 and Wan2.1-Fun-1.3B-Control: Apache-2.0 on their Hugging Face pages. They are downloaded by `docker/fetch_data.sh`; nothing of them is in the image.
- `docker/prompt_embedding.safetensors` (25 kB): three vectors of 4096 numbers, the output of the umT5-XXL encoder for the two fixed prompts. Computed by us with `docker/make_prompt_embedding.py`
  from `city96/umt5-xxl-encoder-gguf` (Apache-2.0), an 8-bit copy of the encoder in Wan2.1 (Apache-2.0). It saves the download of 11 GB.
- MoGe code: MIT, installed from its own repository. MoGe weights: CC BY-NC-SA 4.0, not used by the demo.

## Reviewer note (2026-12-26)

The depth errors were computed again from the 24 saved predictions with separate code: equal to the table (parametric set within 0.01 for REL;
RMSE 88.8 instead of 90.4 cm at 0.3-1.5 m, where a few pixels decide it), also for the range 0.3 to 5 m. The criterion file is older than the first
run. `partial` is correct: the criterion fails, the metric code is our own, and the row of the paper is the 14B model.

## Test of this branch (2026-12-26)

On the computer of the replication (RTX 3090), containers with 3 CPUs and 24 GB.

- **Build** from a fresh clone (without Git LFS files) and without cache: works, 7.1 GB. The embedding file has the right content.
- **Evaluation** of the 24 saved predictions (`REUSE=1`): all rows as in the first replication, and the demo ends with `FAIL` (d1.10 and RMSE not met).
- **New inference** on three sequences (`test/0826_0001`, `test/0827_table_with_robot_0015`, `parametric_train/test/8`): the predictions are bit by bit the same as those of the first replication. The demo ends with
  "sample, no verdict", as it should with other than the 12 sequences.
- `docker/fetch_data.sh` was run with all 28 parametric sequences and files already present; the 16 new sequences had been downloaded from the same addresses. The complete download was not repeated.
- Changes since the first replication: the demo prints each limit, gives no verdict for a sample, and has the row "0.3-5 m" (not part of the criterion); the embedding file no longer needs Git LFS.
