import os, cv2
import gradio as gr
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("optisight_model.keras")

def make_gradcam(img_array):
    base_layer = model.get_layer("mobilenetv2_1.00_224")
    conv_model = tf.keras.Model(base_layer.inputs, base_layer.get_layer("Conv_1").output)
    x = tf.cast(img_array, tf.float32)
    with tf.GradientTape() as tape:
        conv_out = conv_model(x)
        tape.watch(conv_out)
        pooled = model.get_layer("global_average_pooling2d")(conv_out)
        pred = model.get_layer("dense")(pooled)
    grads = tape.gradient(pred, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = np.maximum(tf.reduce_sum(conv_out[0] * weights, axis=-1).numpy(), 0)
    cam = cv2.resize(cam / (cam.max() + 1e-8), (224, 224))
    heatmap = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base_rgb = np.uint8(np.clip(img_array[0] * 255.0, 0, 255))
    return cv2.addWeighted(base_rgb, 0.6, heatmap, 0.4, 0)

def predict_dr(pil_img):
    if pil_img is None:
        return None, "Please upload an eye image."
    img_rgb = np.array(pil_img.convert("RGB").resize((224, 224)))
    inp = np.expand_dims(img_rgb.astype("float32") / 255.0, axis=0)
    prob = float(model.predict(inp, verbose=0)[0][0])
    overlay = make_gradcam(inp)
    if prob >= 0.5:
        verdict = f"Referable DR (Risk: {prob * 100:.1f}%) — Send to eye specialist."
    else:
        verdict = f"Non-Referable DR (Risk: {prob * 100:.1f}%) — Routine yearly check."
    return overlay, verdict

demo = gr.Interface(
    fn=predict_dr,
    inputs=gr.Image(type="pil", label="Upload Retinal Image"),
    outputs=[
        gr.Image(type="numpy", label="Heatmap (Highlighted Spots)"),
        gr.Textbox(label="OptiSight AI Result"),
    ],
    title="OptiSight AI — Diabetic Retinopathy Screening",
    description="Cloud IoMT Screening Prototype | MobileNetV2 + Grad-CAM Lesion Heatmap",
)

demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
