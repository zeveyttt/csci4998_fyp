# BAIFCNE Web UI

Allow uses to upload before-and-after meal images, and visualize the intake results


## Run

```bash
conda activate fyp
python web/server.py --port 8765
```

open開啟 http://127.0.0.1:8765

- Upload before-and-after images with HK$1coin as calibrator
- Server use `coin_mode="auto"` to run the geometric pipeline, then rag and llm to generate report