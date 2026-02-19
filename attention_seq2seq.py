import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense, Attention
from tensorflow.keras.models import Model

def build_attention_model(input_len, n_features, output_len):
    encoder_inputs = Input(shape=(input_len, n_features))
    encoder_lstm = LSTM(64, return_sequences=True, return_state=True)
    encoder_outputs, state_h, state_c = encoder_lstm(encoder_inputs)

    decoder_inputs = Input(shape=(output_len, 1))
    decoder_lstm = LSTM(64, return_sequences=True)
    decoder_outputs = decoder_lstm(decoder_inputs, initial_state=[state_h, state_c])

    attention = Attention()
    context = attention([decoder_outputs, encoder_outputs])

    concat = tf.concat([decoder_outputs, context], axis=-1)
    outputs = Dense(1)(concat)

    model = Model([encoder_inputs, decoder_inputs], outputs)
    model.compile(optimizer="adam", loss="mse")

    return model