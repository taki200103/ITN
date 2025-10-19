# Inverse Text Normalization (ITN)

## 📌 Description
This project performs inverse text normalization — transforming spoken-form text into its written form.

**Example:**  
- `"thirteen forty"` ➡️ `"13:40"`  
- `"twenty twenty-four"` ➡️ `"2024"`

It is useful for applications such as Text-to-Speech (TTS) and Automatic Speech Recognition (ASR), where spoken outputs must be converted back into normalized written text.

---

## 🚀 How to Use

### 🏋️‍♂️ Train the Model

To train the model, simply run:

```bash
python main.py
```

---

### 🔍 Run Inference

To test the model using pretrained weights:

1. **Download pretrained weights** from this link:  
   👉 [Pretrained Weights](https://husteduvn-my.sharepoint.com/:f:/g/personal/hoang_nh226107_sis_hust_edu_vn/Eiz75Nb6mohDiowO2mY7jysBpWp1IxG3OB--z2o5oW2oug?e=xEbCMB)

2. **Place the downloaded weights** in your local machine.

3. **Update the model checkpoint path** in `infer.py` to match the downloaded file.

4. **Run the inference script**:

```bash
python infer.py
```

---

## 📁 Project Structure

- `main.py` — script for training
- `infer.py` — script for running inference
- `model/` — model definition and configuration
- `data/` — training and evaluation data
- `outputs/` — training outputs and logs

---

## 📄 License

This project is for academic and research purposes only.
