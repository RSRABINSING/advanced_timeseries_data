import numpy as np
from preprocess import preprocess
from baseline_lstm import build_lstm
from attention_seq2seq import build_attention_model

X_train, y_train, X_val, y_val, X_test, y_test, scaler = preprocess()

# Baseline LSTM
lstm = build_lstm(X_train.shape[1:], y_train.shape[1])
lstm.fit(X_train, y_train, epochs=10, validation_data=(X_val, y_val))

# Decoder inputs for attention model
decoder_train = np.zeros((len(y_train), y_train.shape[1], 1))
decoder_val = np.zeros((len(y_val), y_val.shape[1], 1))

attn = build_attention_model(X_train.shape[1], X_train.shape[2], y_train.shape[1])
attn.fit([X_train, decoder_train], y_train[..., None], epochs=10,
         validation_data=([X_val, decoder_val], y_val[..., None]))

print("Training complete")