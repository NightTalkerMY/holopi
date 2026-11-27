# DART Final Participant Protocol

Final videos use the names `p1_v1.mp4` through `p10_v4.mp4` and are placed in `../participant-videos/`.

| Video | Condition | Gesture count |
|---|---|---:|
| `v1` | Natural pace, plain white wall | 12 |
| `v2` | Natural pace, furnished background | 12 |
| `v3` | Fast pace, plain white wall | 12 |
| `v4` | Slow pace, plain white wall | 12 |

Every video contains Swipe Up, Swipe Down, Swipe Left, Swipe Right, Grab and Expand, followed by the same sequence a second time. Gestures are performed near the centre of the frame.

Annotate the complete batch with:

```bash
python3 code/annotate_participant_videos.py --annotator A01
```

The interface displays the current `pN_vM` identifier and progress among the 40 expected videos. It advances to the next gesture automatically after each boundary and to the next video after 12 boundaries.

One consistent annotator labels all final videos using the same frame-level boundary rules. The study does not claim inter-annotator agreement.

Once all annotations are complete, `python3 code/run_final_study.py` performs all non-manual processing. Raw MP4 pixels remain in `participant-videos/`; only derived landmark streams and provenance are written to `raw-data/`.

