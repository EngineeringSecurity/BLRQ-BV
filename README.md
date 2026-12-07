I. Complete Model Execution Pipeline

cd /path/to/BLRQ-BV

TEXT_DIR="shared-nvme/DataSet-Twitter16/twitter16txt"
IMAGE_DIR="shared-nvme/twitter16/twitter16_image"
BERT_MODEL_DIR="shared-nvme/bert-base-uncased"

# 1. Generate two-dimensional BERT rumor probability features
python BERT.py \
  --model-path "${BERT_MODEL_DIR}" \
  --input-dir "${TEXT_DIR}" \
  --output-dir ./bert_twitter16txt_npy

# 2. Generate 1024-dimensional BiLSTM sequence features
python BiLSTM.py \
  --data-dir "${TEXT_DIR}" \
  --output-dir ./bilstm_twitter16 \
  --seed 42

# 3. Generate LIL-QHN quantum features
python LIL_QHN.py \
  --prob-dir ./bert_twitter16txt_npy \
  --output-dir ./lil_qhn_twitter16 \
  --seed 42 \
  --num-qubits 4

# 4. Train and evaluate the complete three-modality fusion model BLRQ-BV
python BLRQ-BV.py \
  --image-dir "${IMAGE_DIR}" \
  --quantum-dir ./lil_qhn_twitter16/quantum_features \
  --seq-dir ./bilstm_twitter16/bilstm_features \
  --output-dir ./BLRQ-BV_twitter16 \
  --seed 42

II. Paper Errata

1. In Fig. 1, "Overall Architecture of the Proposed Model (BLRQ-BV)," "ReUL" is an incorrect label and should be corrected to "ReLU."

2. In Appendix A, "Open-Source Dataset Used in This Article," the original text states:

"Twitter16 [17] is an English social media dataset comprising 207 rumor events and 611 other events."

There is a typographical error in the reported number of rumor events. The corrected text should read:

"Twitter16 [17] is an English social media dataset with four event categories, comprising 205 rumor events and 613 other events; we use its rumor (205) and non-rumor (205) categories as a binary subset for social media rumor detection in this paper."

The purpose of these errata is to further  clarify the details of the model, avoid potential misunderstanding, and facilitate reproducibility.
