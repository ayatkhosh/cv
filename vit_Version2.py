# vit.py (same API as before) - compatible with train_colab.py and test_colab.py
import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense, Dropout, LayerNormalization, MultiHeadAttention, Input
from tensorflow.keras.layers import Embedding, Add, Concatenate
from tensorflow.keras.models import Model

class ClassToken(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        hidden_dim = input_shape[-1]
        w_init = tf.random_normal_initializer()
        self.w = self.add_weight(
            name="cls_token",
            shape=(1, 1, hidden_dim),
            initializer=w_init,
            trainable=True,
            dtype=self.dtype
        )

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        cls = tf.broadcast_to(self.w, [batch_size, 1, tf.shape(self.w)[-1]])
        return cls

def mlp(x, cf):
    x = Dense(cf["mlp_dim"], activation="gelu")(x)
    x = Dropout(cf["dropout_rate"])(x)
    x = Dense(cf["hidden_dim"])(x)
    x = Dropout(cf["dropout_rate"])(x)
    return x

def transformer_encoder(x, cf):
    skip_1 = x
    x = LayerNormalization(epsilon=1e-6)(x)
    x = MultiHeadAttention(num_heads=cf["num_heads"], key_dim=cf["hidden_dim"] // cf["num_heads"], dropout=cf["dropout_rate"])(x, x)
    x = Add()([x, skip_1])

    skip_2 = x
    x = LayerNormalization(epsilon=1e-6)(x)
    x = mlp(x, cf)
    x = Add()([x, skip_2])
    return x

def ViT(cf):
    input_shape = (cf["num_patches"], cf["patch_size"] * cf["patch_size"] * cf["num_channels"])
    inputs = Input(shape=input_shape)

    patch_embed = Dense(cf["hidden_dim"], name="patch_embed")(inputs)

    positions = tf.range(start=0, limit=cf["num_patches"], delta=1)
    pos_embed_layer = Embedding(input_dim=cf["num_patches"], output_dim=cf["hidden_dim"], name="pos_embedding")
    pos_embed = pos_embed_layer(positions)
    pos_embed = tf.expand_dims(pos_embed, axis=0)
    embed = patch_embed + pos_embed

    token = ClassToken(name="class_token")(embed)
    x = Concatenate(axis=1)([token, embed])

    for i in range(cf["num_layers"]):
        x = transformer_encoder(x, cf)

    x = LayerNormalization(epsilon=1e-6)(x)
    x = x[:, 0, :]
    outputs = Dense(cf["num_classes"], activation="softmax", name="classifier")(x)

    model = Model(inputs=inputs, outputs=outputs, name="ViT_Custom")
    return model

if __name__ == "__main__":
    config = {
        "num_layers": 4,
        "hidden_dim": 128,
        "mlp_dim": 256,
        "num_heads": 4,
        "dropout_rate": 0.1,
        "num_patches": 64,
        "patch_size": 25,
        "num_channels": 3,
        "num_classes": 5,
    }
    model = ViT(config)
    model.summary()