# main.py
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from rembg import remove
from PIL import Image
import io
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/remove-bg")
async def remove_bg(file: UploadFile = File(...)):
    input_data = await file.read()
    output_data = remove(input_data)
    return Response(content=output_data, media_type="image/png")

@app.post("/remove-bg-refine")
async def refine(file: UploadFile = File(...), mask: UploadFile = File(...)):
    try:
        orig_bytes = await file.read()
        mask_bytes = await mask.read()

        orig = Image.open(io.BytesIO(orig_bytes)).convert("RGBA")
        rembg_bytes = remove(orig_bytes)
        rembg_img = Image.open(io.BytesIO(rembg_bytes)).convert("RGBA")

        # open mask as single-channel and FORCE resize to original size (NEAREST preserves binary mask)
        m = Image.open(io.BytesIO(mask_bytes)).convert("L")
        m = m.resize(orig.size, resample=Image.NEAREST)

        mask_arr = np.array(m)
        # If mask_arr somehow has 3 channels, reduce to one
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[:, :, 0]

        # now mask_arr.shape should == (height, width) == orig.size reversed? PIL size is (W,H)
        # create boolean mask (True = keep original)
        keep = mask_arr > 128

        orig_arr = np.array(orig)
        rembg_arr = np.array(rembg_img)

        # safety check: if shapes mismatch, resize rembg/orig arrays to mask shape (fallback)
        if keep.shape != orig_arr.shape[:2]:
            # resize mask to match orig (shouldn't happen because we forced resize above)
            m = m.resize((orig.width, orig.height), resample=Image.NEAREST)
            mask_arr = np.array(m)
            keep = mask_arr > 128

        out_arr = rembg_arr.copy()
        # Use boolean indexing on first two dims — this will select rows where keep is True
        out_arr[keep] = orig_arr[keep]

        out_img = Image.fromarray(out_arr.astype("uint8"), "RGBA")
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")
    except Exception as e:
        return PlainTextResponse(str(e), status_code=500)
