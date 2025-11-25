from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from rembg import remove, new_session
from PIL import Image
import io
import numpy as np

app = FastAPI()

# 🚀 PRELOAD MODEL ONCE (10x speed boost)
session = new_session("u2net")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/remove-bg")
async def remove_bg(file: UploadFile = File(...)):
    # Stream file into RAM safely
    img_bytes = await file.read()
    output = remove(img_bytes, session=session)   # 🚀 FAST: uses preloaded session
    return Response(content=output, media_type="image/png")


@app.post("/remove-bg-refine")
async def refine(file: UploadFile = File(...), mask: UploadFile = File(...)):
    try:
        orig_bytes = await file.read()
        mask_bytes = await mask.read()

        orig = Image.open(io.BytesIO(orig_bytes)).convert("RGBA")

        # 🚀 FAST: use preloaded model
        rembg_bytes = remove(orig_bytes, session=session)
        rembg_img = Image.open(io.BytesIO(rembg_bytes)).convert("RGBA")

        m = Image.open(io.BytesIO(mask_bytes)).convert("L")
        m = m.resize(orig.size, resample=Image.NEAREST)

        mask_arr = np.array(m)
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[:, :, 0]

        keep = mask_arr > 128

        orig_arr = np.array(orig)
        rembg_arr = np.array(rembg_img)

        out_arr = rembg_arr.copy()
        out_arr[keep] = orig_arr[keep]

        out_img = Image.fromarray(out_arr.astype("uint8"), "RGBA")
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")

    except Exception as e:
        return PlainTextResponse(str(e), status_code=500)
