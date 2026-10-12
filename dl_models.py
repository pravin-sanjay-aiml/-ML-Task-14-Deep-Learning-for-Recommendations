"""
dl_models.py - TensorFlow / Keras model builders for Task 14 (same code is shown inside the notebooks).

  build_softmax_dnn          Phase 2   user-id -> hidden -> psi(x) -> softmax over items
  SoftmaxHead + build_query_tower   Phase 3   same model split in 'query tower' and 'V, b' so sampled softmax can be used
  build_gmf / build_mlp / build_neumf / init_neumf_from_pretrained   Phases 4-5, Exercises 1-2
  build_softmax_side_features   Phase 6   softmax DNN with extra side-feature input
  build_context_softmax      Exercise 3  softmax DNN with a time-of-day context input
  build_wide_deep            Phase 7
  build_gru_next_item        Phase 8
"""
import tensorflow as tf

_normal = lambda: tf.keras.initializers.RandomNormal(stddev=0.01)


def _adam(lr=1e-3):
    return tf.keras.optimizers.Adam(learning_rate=lr)


# ------------------------------------------------------------------ Phase 2 / 3 / 6 / Ex 3 : softmax family
def build_softmax_dnn(n_users, n_items, d=32, hidden=64, lr=1e-3):
    """p_hat = softmax( psi(x) . V^T + b )  with x = user id."""
    user_input = tf.keras.Input(shape=(1,), dtype="int32", name="user_id")
    x = tf.keras.layers.Embedding(n_users, d, name="user_embedding")(user_input)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(hidden, activation="relu", name="hidden")(x)
    psi_x = tf.keras.layers.Dense(d, activation="relu", name="query_embedding")(x)          # psi(x)
    output = tf.keras.layers.Dense(n_items, activation="softmax", name="softmax_out")(psi_x)  # kernel = V^T
    model = tf.keras.Model(user_input, output, name="softmax_dnn")
    model.compile(optimizer=_adam(lr), loss="sparse_categorical_crossentropy")
    return model


def build_query_tower(n_users, d=32, hidden=64, name="query_tower"):
    """Only the query side psi(x); the item side (V, b) lives in SoftmaxHead."""
    user_input = tf.keras.Input(shape=(1,), dtype="int32", name="user_id")
    x = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_users, d, name="user_embedding")(user_input))
    x = tf.keras.layers.Dense(hidden, activation="relu", name="hidden")(x)
    psi_x = tf.keras.layers.Dense(d, activation="relu", name="query_embedding")(x)
    return tf.keras.Model(user_input, psi_x, name=name)


class SoftmaxHead(tf.keras.layers.Layer):
    """Softmax layer weights written out explicitly:  logits = psi . V^T + b   (V = item embedding matrix)."""

    def __init__(self, n_items, d, **kwargs):
        super().__init__(**kwargs)
        self.n_items, self.d = n_items, d

    def build(self, input_shape):
        self.V = self.add_weight(name="V", shape=(self.n_items, self.d), initializer="glorot_uniform", trainable=True)
        self.b = self.add_weight(name="b", shape=(self.n_items,), initializer="zeros", trainable=True)

    def call(self, psi):
        return tf.matmul(psi, self.V, transpose_b=True) + self.b


def build_softmax_side_features(n_users, n_items, n_genres, d=32, hidden=64, use_user_id=True, use_side=True, lr=1e-3):
    """Phase 6: query x = [user-id embedding ; Dense(avg genre of the user's recent movies)].
    use_user_id=False, use_side=True  -> a model that needs NO user id (works for brand-new users)."""
    inputs, parts = [], []
    user_in = tf.keras.Input(shape=(1,), dtype="int32", name="user_id")
    genre_in = tf.keras.Input(shape=(n_genres,), dtype="float32", name="recent_genres")
    if use_user_id:
        inputs.append(user_in)
        parts.append(tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_users, d, name="user_embedding")(user_in)))
    if use_side:
        inputs.append(genre_in)
        parts.append(tf.keras.layers.Dense(16, activation="relu", name="genre_proj")(genre_in))
    x = parts[0] if len(parts) == 1 else tf.keras.layers.Concatenate(name="query_concat")(parts)
    x = tf.keras.layers.Dense(hidden, activation="relu", name="hidden")(x)
    psi_x = tf.keras.layers.Dense(d, activation="relu", name="query_embedding")(x)
    out = tf.keras.layers.Dense(n_items, activation="softmax", name="softmax_out")(psi_x)
    model = tf.keras.Model(inputs, out, name="softmax_side")
    model.compile(optimizer=_adam(lr), loss="sparse_categorical_crossentropy")
    return model


def build_context_softmax(n_users, n_items, n_ctx, d=32, hidden=64, lr=1e-3):
    """Exercise 3: query x = (user id, time-of-day bucket)."""
    user_in = tf.keras.Input(shape=(1,), dtype="int32", name="user_id")
    ctx_in = tf.keras.Input(shape=(1,), dtype="int32", name="time_bucket")
    u = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_users, d, name="user_embedding")(user_in))
    c = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_ctx, 8, name="ctx_embedding")(ctx_in))
    x = tf.keras.layers.Concatenate(name="query_concat")([u, c])
    x = tf.keras.layers.Dense(hidden, activation="relu", name="hidden")(x)
    psi_x = tf.keras.layers.Dense(d, activation="relu", name="query_embedding")(x)
    out = tf.keras.layers.Dense(n_items, activation="softmax", name="softmax_out")(psi_x)
    model = tf.keras.Model([user_in, ctx_in], out, name="softmax_context")
    model.compile(optimizer=_adam(lr), loss="sparse_categorical_crossentropy")
    return model


# ------------------------------------------------------------------ Phases 4-5 : NCF
def build_gmf(n_users, n_items, d=16, lr=1e-3, name="GMF"):
    """GMF:  y_hat = sigmoid( h^T (p * q) )"""
    user_in = tf.keras.Input(shape=(1,), dtype="int32", name="user_id")
    item_in = tf.keras.Input(shape=(1,), dtype="int32", name="item_id")
    p = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_users, d, embeddings_initializer=_normal(), name="gmf_user_emb")(user_in))
    q = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_items, d, embeddings_initializer=_normal(), name="gmf_item_emb")(item_in))
    gmf_vector = tf.keras.layers.Multiply(name="gmf_product")([p, q])                       # p (.) q
    out = tf.keras.layers.Dense(1, activation="sigmoid", name="gmf_out")(gmf_vector)        # h^T . + sigmoid
    model = tf.keras.Model([user_in, item_in], out, name=name)
    model.compile(optimizer=_adam(lr), loss="binary_crossentropy")
    return model


def _mlp_tower(user_in, item_in, n_users, n_items, d):
    """separate embedding tables (NOT shared with GMF); widths 4d -> 2d -> d  (d=16: 64 -> 32 -> 16)"""
    pe = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_users, 2 * d, embeddings_initializer=_normal(), name="mlp_user_emb")(user_in))
    qe = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_items, 2 * d, embeddings_initializer=_normal(), name="mlp_item_emb")(item_in))
    x = tf.keras.layers.Concatenate(name="mlp_concat")([pe, qe])                            # [p ; q]  (width 4d)
    x = tf.keras.layers.Dense(2 * d, activation="relu", name="mlp_dense_1")(x)
    x = tf.keras.layers.Dense(d, activation="relu", name="mlp_dense_2")(x)
    return x


def build_mlp(n_users, n_items, d=16, lr=1e-3, name="MLP"):
    user_in = tf.keras.Input(shape=(1,), dtype="int32", name="user_id")
    item_in = tf.keras.Input(shape=(1,), dtype="int32", name="item_id")
    x = _mlp_tower(user_in, item_in, n_users, n_items, d)
    out = tf.keras.layers.Dense(1, activation="sigmoid", name="mlp_out")(x)
    model = tf.keras.Model([user_in, item_in], out, name=name)
    model.compile(optimizer=_adam(lr), loss="binary_crossentropy")
    return model


def build_neumf(n_users, n_items, d=16, lr=1e-3, name="NeuMF"):
    """NeuMF:  y_hat = sigmoid( h^T [ psi_GMF(p,q) ; psi_MLP(p,q) ] )"""
    user_in = tf.keras.Input(shape=(1,), dtype="int32", name="user_id")
    item_in = tf.keras.Input(shape=(1,), dtype="int32", name="item_id")
    p = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_users, d, embeddings_initializer=_normal(), name="gmf_user_emb")(user_in))
    q = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_items, d, embeddings_initializer=_normal(), name="gmf_item_emb")(item_in))
    gmf_vector = tf.keras.layers.Multiply(name="gmf_product")([p, q])
    mlp_vector = _mlp_tower(user_in, item_in, n_users, n_items, d)
    fused = tf.keras.layers.Concatenate(name="neumf_concat")([gmf_vector, mlp_vector])
    out = tf.keras.layers.Dense(1, activation="sigmoid", name="neumf_out")(fused)
    model = tf.keras.Model([user_in, item_in], out, name=name)
    model.compile(optimizer=_adam(lr), loss="binary_crossentropy")
    return model


def init_neumf_from_pretrained(neumf, gmf, mlp, alpha=0.5):
    """He et al. 2017: copy the GMF / MLP weights into NeuMF; output layer = [alpha*h_gmf ; (1-alpha)*h_mlp]."""
    for lname in ["gmf_user_emb", "gmf_item_emb"]:
        neumf.get_layer(lname).set_weights(gmf.get_layer(lname).get_weights())
    for lname in ["mlp_user_emb", "mlp_item_emb", "mlp_dense_1", "mlp_dense_2"]:
        neumf.get_layer(lname).set_weights(mlp.get_layer(lname).get_weights())
    hg, bg = gmf.get_layer("gmf_out").get_weights()
    hm, bm = mlp.get_layer("mlp_out").get_weights()
    import numpy as np
    neumf.get_layer("neumf_out").set_weights([np.concatenate([alpha * hg, (1 - alpha) * hm], axis=0), alpha * bg + (1 - alpha) * bm])
    return neumf


# ------------------------------------------------------------------ Phase 7 : Wide & Deep
def build_wide_deep(n_users, n_items, n_cross_a, n_cross_b, d=16, lr=1e-3, name="WideAndDeep"):
    """wide : linear model on two cross-product one-hot features (stored as Embedding(n,1) == one_hot @ W)
       deep : user/item embeddings -> MLP -> 1 logit
       output = sigmoid( wide_logit + deep_logit )"""
    user_in = tf.keras.Input(shape=(1,), dtype="int32", name="user_id")
    item_in = tf.keras.Input(shape=(1,), dtype="int32", name="item_id")
    ca_in = tf.keras.Input(shape=(1,), dtype="int32", name="cross_usergenre_x_itemgenre")
    cb_in = tf.keras.Input(shape=(1,), dtype="int32", name="cross_usergenre_x_item")
    wa = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_cross_a, 1, embeddings_initializer="zeros", name="wide_cross_a")(ca_in))
    wb = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_cross_b, 1, embeddings_initializer="zeros", name="wide_cross_b")(cb_in))
    wide_logit = tf.keras.layers.Add(name="wide_logit")([wa, wb])
    pe = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_users, 2 * d, embeddings_initializer=_normal(), name="deep_user_emb")(user_in))
    qe = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_items, 2 * d, embeddings_initializer=_normal(), name="deep_item_emb")(item_in))
    x = tf.keras.layers.Concatenate(name="deep_concat")([pe, qe])
    x = tf.keras.layers.Dense(2 * d, activation="relu", name="deep_dense_1")(x)
    x = tf.keras.layers.Dense(d, activation="relu", name="deep_dense_2")(x)
    deep_logit = tf.keras.layers.Dense(1, name="deep_logit")(x)                              # linear, no activation
    logit = tf.keras.layers.Add(name="joint_logit")([wide_logit, deep_logit])
    out = tf.keras.layers.Activation("sigmoid", name="sigmoid")(logit)
    model = tf.keras.Model([user_in, item_in, ca_in, cb_in], out, name=name)
    model.compile(optimizer=_adam(lr), loss="binary_crossentropy")
    return model


# ------------------------------------------------------------------ Phase 8 : GRU session model
def build_gru_next_item(n_items, seq_len=5, d=32, units=64, lr=1e-3):
    """Embedding -> GRU -> Dense(n_items, softmax).  Item ids are shifted by +1; 0 = padding."""
    seq_in = tf.keras.Input(shape=(seq_len,), dtype="int32", name="recent_items")
    x = tf.keras.layers.Embedding(n_items + 1, d, mask_zero=True, name="item_embedding")(seq_in)
    x = tf.keras.layers.GRU(units, name="session_gru")(x)
    out = tf.keras.layers.Dense(n_items, activation="softmax", name="next_item_softmax")(x)
    model = tf.keras.Model(seq_in, out, name="gru_next_item")
    model.compile(optimizer=_adam(lr), loss="sparse_categorical_crossentropy")
    return model
