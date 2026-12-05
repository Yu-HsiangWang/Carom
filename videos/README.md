# Videos

The course asks for both videos to live in this folder and to be linked from the README's Video Links section.

| File | Length | For | Status |
|---|---|---|---|
| `demo.mp4` | 3–5 min | a non-specialist: what Carom does and why it matters, shown with slides, the running app and results; no code | TBD |
| `walkthrough.mp4` | 9:48 | an ML engineer: how the code works, where the learning happens, what was hard, and where the contributions are | Done |
| `clips/` | short | gameplay clips for the README and the demo | TBD |

The scripts for both videos are in [docs/video_scripts.md](../docs/video_scripts.md): for each segment, its time, what is on screen, the narration and where its numbers come from.

GitHub rejects files over 100 MB. A 1080p screen recording usually fits after re-encoding:

```bash
ffmpeg -i raw_demo.mov -c:v libx264 -crf 28 -preset slow -vf "scale=-2:1080" -c:a aac -b:a 96k videos/demo.mp4
```

If a file is still too large, drop to 720p (`scale=-2:720`) or track it with Git LFS (`git lfs track "videos/*.mp4"`). After adding a video, replace its TBD line in the README with a link to the file.
