"""Keras architectures used in the IMDb dropout study."""

from .data import MAX_LEN, VOCAB_SIZE

HIDDEN_DEPTH = {"flat": 2, "gap": 2, "cnn": 1, "gru": 1, "lstm": 1, "trf": 1}


def build_model(*, arch="flat", dropout=0.0, placement="both", seed=0,
                width=128, depth=None, lr=1e-3, embed_dim=64, encoder_width=None):
    """Build a classifier with explicit dropout seeds for paired comparisons."""
    from tensorflow import keras
    from tensorflow.keras import layers

    if arch not in HIDDEN_DEPTH:
        raise ValueError(f"Unknown architecture: {arch}")
    if encoder_width is not None and arch not in ("cnn", "gru"):
        raise ValueError("Only the CNN and GRU support a configurable encoder width.")
    if placement not in ("both", "input", "hidden", "word", "emb"):
        raise ValueError(f"Unknown dropout placement: {placement}")
    if depth is None:
        depth = HIDDEN_DEPTH[arch]
    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")
    x = layers.Embedding(VOCAB_SIZE, embed_dim, mask_zero=arch in ("gap", "gru", "lstm"))(inputs)
    if placement == "word" and dropout:
        # A shared mask across embedding dimensions removes a whole token.
        x = layers.Dropout(dropout, noise_shape=(None, MAX_LEN, 1), seed=1000 * seed + 500)(x)
    if placement == "emb" and dropout:
        x = layers.Dropout(dropout, seed=1000 * seed + 700)(x)

    if arch == "flat":
        x = layers.Flatten()(x)
    elif arch == "gap":
        x = layers.GlobalAveragePooling1D()(x)
    elif arch == "cnn":
        x = layers.Conv1D(128 if encoder_width is None else encoder_width, 5, activation="relu")(x)
        x = layers.GlobalMaxPooling1D()(x)
    elif arch == "lstm":
        x = layers.LSTM(64)(x)
    elif arch == "gru":
        x = layers.GRU(94 if encoder_width is None else encoder_width)(x)
    elif arch == "trf":
        positions = layers.Embedding(MAX_LEN, embed_dim)(keras.ops.arange(MAX_LEN))
        x = x + positions
        attention = layers.MultiHeadAttention(num_heads=2, key_dim=32, dropout=0.0)(x, x)
        x = layers.LayerNormalization()(x + attention)
        features = layers.Dense(128, activation="relu")(x)
        features = layers.Dense(embed_dim)(features)
        x = layers.LayerNormalization()(x + features)
        x = layers.GlobalAveragePooling1D()(x)

    if placement in ("input", "both") and dropout:
        x = layers.Dropout(dropout, seed=1000 * seed)(x)
    for i in range(depth):
        x = layers.Dense(width, activation="relu")(x)
        if placement in ("hidden", "both") and dropout:
            x = layers.Dropout(dropout, seed=1000 * seed + i + 1)(x)
    output = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, output)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model
