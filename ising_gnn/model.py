from __future__ import annotations

import numpy as np

_TF = None


def require_tensorflow():
    global _TF
    if _TF is None:
        import tensorflow as tf  # type: ignore

        _TF = tf
    return _TF


def try_enable_gpu_memory_growth():
    tf = require_tensorflow()
    try:
        gpus = tf.config.list_physical_devices("GPU")
    except Exception:
        gpus = []
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass


def set_global_seed(seed: int | None = None):
    if seed is None:
        return
    np.random.seed(int(seed))
    tf = require_tensorflow()
    tf.keras.utils.set_random_seed(int(seed))


def compile_phase_classifier(model, learning_rate: float = 1e-3):
    tf = require_tensorflow()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def compile_multitask_phase_classifier(
    model,
    learning_rate: float = 1e-3,
    phase_loss_weight: float = 1.0,
    aux_loss_weight: float = 0.2,
):
    tf = require_tensorflow()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            "phase_head": "sparse_categorical_crossentropy",
            "aux_head": "mse",
        },
        loss_weights={
            "phase_head": float(phase_loss_weight),
            "aux_head": float(aux_loss_weight),
        },
        metrics={
            "phase_head": ["accuracy"],
            "aux_head": ["mae"],
        },
    )
    return model


def build_3d_cnn_classifier(
    input_shape: tuple[int, int, int, int],
    base_filters: int = 16,
    dropout: float = 0.25,
    l2: float = 1e-4,
    use_masked_pooling: bool = True,
):
    tf = require_tensorflow()
    reg = tf.keras.regularizers.l2(l2)

    inputs = tf.keras.Input(shape=input_shape, name="voxel_input")
    site_mask = tf.keras.layers.Lambda(lambda t: t[..., 1:2], name="voxel_mask")(inputs)
    x = inputs
    for idx, filters in enumerate((base_filters, base_filters * 2, base_filters * 4), start=1):
        x = tf.keras.layers.Conv3D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
            kernel_regularizer=reg,
            name=f"conv3d_{idx}",
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn3d_{idx}")(x)
        x = tf.keras.layers.Activation("relu", name=f"relu3d_{idx}")(x)
        x = tf.keras.layers.Dropout(dropout, name=f"drop3d_{idx}")(x)

    if use_masked_pooling:
        x = MaskedGlobalAveragePooling3D(name="masked_gap3d")([x, site_mask])
    else:
        x = tf.keras.layers.GlobalAveragePooling3D(name="gap3d")(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="phase_head")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="cnn3d_phase_classifier")
    return model


class MaskedGlobalAveragePooling3D(require_tensorflow().keras.layers.Layer):
    def call(self, inputs):
        tf = require_tensorflow()
        x, mask = inputs
        if mask is None:
            return tf.reduce_mean(x, axis=(1, 2, 3))
        denom = tf.reduce_sum(mask, axis=(1, 2, 3), keepdims=False)
        denom = tf.where(denom > 0.0, denom, tf.ones_like(denom))
        return tf.reduce_sum(x * mask, axis=(1, 2, 3)) / denom


class DenseGraphConv(require_tensorflow().keras.layers.Layer):
    def __init__(self, units: int, activation: str | None = "relu", dropout: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = require_tensorflow().keras.activations.get(activation)
        self.dropout = float(dropout)
        self.dropout_layer = require_tensorflow().keras.layers.Dropout(self.dropout)

    def build(self, input_shape):
        tf = require_tensorflow()
        feat_dim = int(input_shape[0][-1])
        self.kernel = self.add_weight(
            name="kernel",
            shape=(feat_dim, self.units),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.bias = self.add_weight(
            name="bias",
            shape=(self.units,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs, training=None):
        tf = require_tensorflow()
        x, adjacency, mask = inputs
        batch = tf.shape(x)[0]
        n_nodes = tf.shape(x)[1]
        eye = tf.eye(n_nodes, batch_shape=[batch], dtype=adjacency.dtype)
        adj = adjacency + eye
        if mask is not None:
            pair_mask = tf.matmul(mask, mask, transpose_b=True)
            adj = adj * pair_mask

        degree = tf.reduce_sum(adj, axis=-1, keepdims=True)
        degree = tf.where(degree > 0.0, degree, tf.ones_like(degree))
        msg = tf.matmul(adj / degree, x)
        out = tf.tensordot(msg, self.kernel, axes=1) + self.bias
        if self.activation is not None:
            out = self.activation(out)
        if self.dropout > 0.0:
            out = self.dropout_layer(out, training=training)
        if mask is not None:
            out = out * mask
        return out


class MaskedGlobalAveragePooling1D(require_tensorflow().keras.layers.Layer):
    def call(self, inputs):
        tf = require_tensorflow()
        x, mask = inputs
        if mask is None:
            return tf.reduce_mean(x, axis=1)
        denom = tf.reduce_sum(mask, axis=1)
        denom = tf.where(denom > 0.0, denom, tf.ones_like(denom))
        return tf.reduce_sum(x * mask, axis=1) / denom


class DenseGINConv(require_tensorflow().keras.layers.Layer):
    def __init__(self, units: int, activation: str | None = "relu", dropout: float = 0.0, train_eps: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = require_tensorflow().keras.activations.get(activation)
        self.dropout = float(dropout)
        self.train_eps = bool(train_eps)
        self.dropout_layer = require_tensorflow().keras.layers.Dropout(self.dropout)
        self.proj_1 = require_tensorflow().keras.layers.Dense(self.units, activation="relu", name=f"{self.name}_dense1")
        self.proj_2 = require_tensorflow().keras.layers.Dense(self.units, activation=None, name=f"{self.name}_dense2")

    def build(self, input_shape):
        if self.train_eps:
            self.eps = self.add_weight(
                name="eps",
                shape=(),
                initializer="zeros",
                trainable=True,
            )
        else:
            self.eps = None
        super().build(input_shape)

    def call(self, inputs, training=None):
        tf = require_tensorflow()
        x, adjacency, mask = inputs
        batch = tf.shape(x)[0]
        n_nodes = tf.shape(x)[1]
        eye = tf.eye(n_nodes, batch_shape=[batch], dtype=adjacency.dtype)
        adj = adjacency + eye
        if mask is not None:
            pair_mask = tf.matmul(mask, mask, transpose_b=True)
            adj = adj * pair_mask
        neigh = tf.matmul(adj, x)
        scale = 1.0 if self.eps is None else (1.0 + self.eps)
        out = neigh + scale * x
        out = self.proj_1(out)
        out = self.proj_2(out)
        if self.activation is not None:
            out = self.activation(out)
        if self.dropout > 0.0:
            out = self.dropout_layer(out, training=training)
        if mask is not None:
            out = out * mask
        return out


class SparseGraphConv(require_tensorflow().keras.layers.Layer):
    def __init__(self, units: int, activation: str | None = "relu", dropout: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = require_tensorflow().keras.activations.get(activation)
        self.dropout = float(dropout)
        self.dropout_layer = require_tensorflow().keras.layers.Dropout(self.dropout)

    def build(self, input_shape):
        tf = require_tensorflow()
        feat_dim = int(input_shape[0][-1])
        self.kernel = self.add_weight(
            name="kernel",
            shape=(feat_dim, self.units),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.bias = self.add_weight(
            name="bias",
            shape=(self.units,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs, training=None):
        tf = require_tensorflow()
        x, edge_index = inputs
        x = tf.convert_to_tensor(x)
        edge_index = tf.cast(edge_index, tf.int32)
        n_nodes = tf.shape(x)[0]

        src = edge_index[:, 0]
        dst = edge_index[:, 1]
        self_idx = tf.range(n_nodes, dtype=tf.int32)
        src_all = tf.concat([src, dst, self_idx], axis=0)
        dst_all = tf.concat([dst, src, self_idx], axis=0)

        degree = tf.math.unsorted_segment_sum(
            tf.ones((tf.shape(dst_all)[0], 1), dtype=x.dtype),
            dst_all,
            num_segments=n_nodes,
        )
        degree = tf.where(degree > 0.0, degree, tf.ones_like(degree))
        msg = tf.gather(x, src_all)
        agg = tf.math.unsorted_segment_sum(msg, dst_all, num_segments=n_nodes) / degree
        out = tf.matmul(agg, self.kernel) + self.bias
        if self.activation is not None:
            out = self.activation(out)
        if self.dropout > 0.0:
            out = self.dropout_layer(out, training=training)
        return out


class SparseGINConv(require_tensorflow().keras.layers.Layer):
    def __init__(self, units: int, activation: str | None = "relu", dropout: float = 0.0, train_eps: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = require_tensorflow().keras.activations.get(activation)
        self.dropout = float(dropout)
        self.train_eps = bool(train_eps)
        self.dropout_layer = require_tensorflow().keras.layers.Dropout(self.dropout)
        self.proj_1 = require_tensorflow().keras.layers.Dense(self.units, activation="relu", name=f"{self.name}_dense1")
        self.proj_2 = require_tensorflow().keras.layers.Dense(self.units, activation=None, name=f"{self.name}_dense2")

    def build(self, input_shape):
        if self.train_eps:
            self.eps = self.add_weight(
                name="eps",
                shape=(),
                initializer="zeros",
                trainable=True,
            )
        else:
            self.eps = None
        super().build(input_shape)

    def call(self, inputs, training=None):
        tf = require_tensorflow()
        x, edge_index = inputs
        x = tf.convert_to_tensor(x)
        edge_index = tf.cast(edge_index, tf.int32)
        n_nodes = tf.shape(x)[0]

        src = edge_index[:, 0]
        dst = edge_index[:, 1]
        src_all = tf.concat([src, dst], axis=0)
        dst_all = tf.concat([dst, src], axis=0)
        neigh = tf.math.unsorted_segment_sum(tf.gather(x, src_all), dst_all, num_segments=n_nodes)
        scale = 1.0 if self.eps is None else (1.0 + self.eps)
        out = neigh + scale * x
        out = self.proj_1(out)
        out = self.proj_2(out)
        if self.activation is not None:
            out = self.activation(out)
        if self.dropout > 0.0:
            out = self.dropout_layer(out, training=training)
        return out


class SparseEdgeMessagePassing(require_tensorflow().keras.layers.Layer):
    def __init__(
        self,
        units: int,
        activation: str | None = "relu",
        dropout: float = 0.0,
        edge_hidden_dim: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = require_tensorflow().keras.activations.get(activation)
        self.dropout = float(dropout)
        self.edge_hidden_dim = None if edge_hidden_dim is None else int(edge_hidden_dim)
        self.dropout_layer = require_tensorflow().keras.layers.Dropout(self.dropout)

    def build(self, input_shape):
        tf = require_tensorflow()
        hidden_dim = self.units if self.edge_hidden_dim is None else self.edge_hidden_dim
        self.msg_dense_1 = tf.keras.layers.Dense(hidden_dim, activation="relu", name=f"{self.name}_msg_dense1")
        self.msg_dense_2 = tf.keras.layers.Dense(self.units, activation=None, name=f"{self.name}_msg_dense2")
        self.self_dense = tf.keras.layers.Dense(self.units, activation=None, name=f"{self.name}_self_dense")
        super().build(input_shape)

    def call(self, inputs, training=None):
        tf = require_tensorflow()
        x, edge_index, edge_attr = inputs
        x = tf.convert_to_tensor(x)
        edge_index = tf.cast(edge_index, tf.int32)
        edge_attr = tf.cast(edge_attr, x.dtype)
        n_nodes = tf.shape(x)[0]

        src = edge_index[:, 0]
        dst = edge_index[:, 1]
        x_src = tf.gather(x, src)
        x_dst = tf.gather(x, dst)
        msg_input = tf.concat([x_src, x_dst, edge_attr], axis=-1)
        msg = self.msg_dense_1(msg_input)
        msg = self.msg_dense_2(msg)
        degree = tf.math.unsorted_segment_sum(
            tf.ones((tf.shape(dst)[0], 1), dtype=x.dtype),
            dst,
            num_segments=n_nodes,
        )
        degree = tf.where(degree > 0.0, degree, tf.ones_like(degree))
        agg = tf.math.unsorted_segment_sum(msg, dst, num_segments=n_nodes) / degree
        out = self.self_dense(x) + agg
        if self.activation is not None:
            out = self.activation(out)
        if self.dropout > 0.0:
            out = self.dropout_layer(out, training=training)
        return out


class SparseEdgeDegreeMessagePassing(require_tensorflow().keras.layers.Layer):
    def __init__(
        self,
        units: int,
        activation: str | None = "relu",
        dropout: float = 0.0,
        edge_hidden_dim: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = require_tensorflow().keras.activations.get(activation)
        self.dropout = float(dropout)
        self.edge_hidden_dim = None if edge_hidden_dim is None else int(edge_hidden_dim)
        self.dropout_layer = require_tensorflow().keras.layers.Dropout(self.dropout)

    def build(self, input_shape):
        tf = require_tensorflow()
        hidden_dim = self.units if self.edge_hidden_dim is None else self.edge_hidden_dim
        self.msg_dense_1 = tf.keras.layers.Dense(hidden_dim, activation="relu", name=f"{self.name}_msg_dense1")
        self.msg_dense_2 = tf.keras.layers.Dense(self.units, activation=None, name=f"{self.name}_msg_dense2")
        self.update_dense_1 = tf.keras.layers.Dense(hidden_dim, activation="relu", name=f"{self.name}_upd_dense1")
        self.update_dense_2 = tf.keras.layers.Dense(self.units, activation=None, name=f"{self.name}_upd_dense2")
        super().build(input_shape)

    def call(self, inputs, training=None):
        tf = require_tensorflow()
        x, edge_index, edge_attr = inputs
        x = tf.convert_to_tensor(x)
        edge_index = tf.cast(edge_index, tf.int32)
        edge_attr = tf.cast(edge_attr, x.dtype)
        n_nodes = tf.shape(x)[0]

        src = edge_index[:, 0]
        dst = edge_index[:, 1]
        x_src = tf.gather(x, src)
        x_dst = tf.gather(x, dst)
        msg_input = tf.concat([x_src, x_dst, edge_attr], axis=-1)
        msg = self.msg_dense_1(msg_input)
        msg = self.msg_dense_2(msg)

        degree = tf.math.unsorted_segment_sum(
            tf.ones((tf.shape(dst)[0], 1), dtype=x.dtype),
            dst,
            num_segments=n_nodes,
        )
        degree = tf.where(degree > 0.0, degree, tf.ones_like(degree))
        msg_sum = tf.math.unsorted_segment_sum(msg, dst, num_segments=n_nodes)
        msg_mean = msg_sum / degree
        update_input = tf.concat([x, msg_sum, msg_mean, tf.math.log1p(degree)], axis=-1)
        out = self.update_dense_1(update_input)
        out = self.update_dense_2(out)
        if self.activation is not None:
            out = self.activation(out)
        if self.dropout > 0.0:
            out = self.dropout_layer(out, training=training)
        return out


class SparseEdgeSumMessagePassing(require_tensorflow().keras.layers.Layer):
    def __init__(
        self,
        units: int,
        activation: str | None = "relu",
        dropout: float = 0.0,
        edge_hidden_dim: int | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = require_tensorflow().keras.activations.get(activation)
        self.dropout = float(dropout)
        self.edge_hidden_dim = None if edge_hidden_dim is None else int(edge_hidden_dim)
        self.dropout_layer = require_tensorflow().keras.layers.Dropout(self.dropout)

    def build(self, input_shape):
        tf = require_tensorflow()
        hidden_dim = self.units if self.edge_hidden_dim is None else self.edge_hidden_dim
        self.msg_dense_1 = tf.keras.layers.Dense(hidden_dim, activation="relu", name=f"{self.name}_msg_dense1")
        self.msg_dense_2 = tf.keras.layers.Dense(self.units, activation=None, name=f"{self.name}_msg_dense2")
        self.update_dense_1 = tf.keras.layers.Dense(hidden_dim, activation="relu", name=f"{self.name}_upd_dense1")
        self.update_dense_2 = tf.keras.layers.Dense(self.units, activation=None, name=f"{self.name}_upd_dense2")
        super().build(input_shape)

    def call(self, inputs, training=None):
        tf = require_tensorflow()
        x, edge_index, edge_attr = inputs
        x = tf.convert_to_tensor(x)
        edge_index = tf.cast(edge_index, tf.int32)
        edge_attr = tf.cast(edge_attr, x.dtype)
        n_nodes = tf.shape(x)[0]

        src = edge_index[:, 0]
        dst = edge_index[:, 1]
        x_src = tf.gather(x, src)
        x_dst = tf.gather(x, dst)
        msg_input = tf.concat([x_src, x_dst, edge_attr], axis=-1)
        msg = self.msg_dense_1(msg_input)
        msg = self.msg_dense_2(msg)
        msg_sum = tf.math.unsorted_segment_sum(msg, dst, num_segments=n_nodes)

        update_input = tf.concat([x, msg_sum], axis=-1)
        out = self.update_dense_1(update_input)
        out = self.update_dense_2(out)
        if self.activation is not None:
            out = self.activation(out)
        if self.dropout > 0.0:
            out = self.dropout_layer(out, training=training)
        return out


class SparseGlobalAveragePooling(require_tensorflow().keras.layers.Layer):
    def call(self, inputs):
        tf = require_tensorflow()
        x, graph_index, graph_count = inputs
        graph_index = tf.cast(graph_index, tf.int32)
        num_graphs = tf.cast(tf.reshape(graph_count, [-1])[0], tf.int32)
        sums = tf.math.unsorted_segment_sum(x, graph_index, num_segments=num_graphs)
        counts = tf.math.unsorted_segment_sum(
            tf.ones((tf.shape(graph_index)[0], 1), dtype=x.dtype),
            graph_index,
            num_segments=num_graphs,
        )
        counts = tf.where(counts > 0.0, counts, tf.ones_like(counts))
        return sums / counts


class SparseGlobalSumPooling(require_tensorflow().keras.layers.Layer):
    def call(self, inputs):
        tf = require_tensorflow()
        x, graph_index, graph_count = inputs
        graph_index = tf.cast(graph_index, tf.int32)
        num_graphs = tf.cast(tf.reshape(graph_count, [-1])[0], tf.int32)
        return tf.math.unsorted_segment_sum(x, graph_index, num_segments=num_graphs)


class SparseGlobalMaxPooling(require_tensorflow().keras.layers.Layer):
    def call(self, inputs):
        tf = require_tensorflow()
        x, graph_index, graph_count = inputs
        graph_index = tf.cast(graph_index, tf.int32)
        num_graphs = tf.cast(tf.reshape(graph_count, [-1])[0], tf.int32)
        pooled = tf.math.unsorted_segment_max(x, graph_index, num_segments=num_graphs)
        return tf.where(tf.math.is_finite(pooled), pooled, tf.zeros_like(pooled))


def _build_sparse_edge_mpnn_backbone(
    x_in,
    e_in,
    ea_in,
    g_in,
    c_in,
    hidden_dim: int = 64,
    n_blocks: int = 4,
    dropout: float = 0.2,
    edge_hidden_dim: int | None = None,
    message_layer_cls=None,
    use_max_readout: bool = False,
):
    tf = require_tensorflow()
    if message_layer_cls is None:
        message_layer_cls = SparseEdgeMessagePassing
    x = tf.keras.layers.Dense(hidden_dim, activation="relu", name="graph_input_proj")(x_in)
    for idx in range(int(n_blocks)):
        shortcut = x
        x = message_layer_cls(
            hidden_dim,
            activation="relu",
            dropout=dropout,
            edge_hidden_dim=edge_hidden_dim,
            name=f"edge_mpnn_block_{idx + 1}_a",
        )([x, e_in, ea_in])
        x = tf.keras.layers.LayerNormalization(name=f"edge_mpnn_ln_{idx + 1}_a")(x)
        x = message_layer_cls(
            hidden_dim,
            activation=None,
            dropout=dropout,
            edge_hidden_dim=edge_hidden_dim,
            name=f"edge_mpnn_block_{idx + 1}_b",
        )([x, e_in, ea_in])
        x = tf.keras.layers.LayerNormalization(name=f"edge_mpnn_ln_{idx + 1}_b")(x)
        x = tf.keras.layers.Add(name=f"edge_mpnn_add_{idx + 1}")([shortcut, x])
        x = tf.keras.layers.Activation("relu", name=f"edge_mpnn_relu_{idx + 1}")(x)
        if dropout > 0.0:
            x = tf.keras.layers.Dropout(dropout, name=f"edge_mpnn_drop_{idx + 1}")(x)
    mean_pooled = SparseGlobalAveragePooling(name="graph_gap")([x, g_in, c_in])
    if not use_max_readout:
        return mean_pooled
    max_pooled = SparseGlobalMaxPooling(name="graph_gmp")([x, g_in, c_in])
    return tf.keras.layers.Concatenate(name="graph_gap_gmp")([mean_pooled, max_pooled])


def build_dense_gnn_classifier(
    max_nodes: int,
    n_node_features: int = 1,
    hidden_dims: tuple[int, int, int] = (32, 64, 128),
    dropout: float = 0.2,
):
    tf = require_tensorflow()
    x_in = tf.keras.Input(shape=(max_nodes, n_node_features), name="node_features")
    a_in = tf.keras.Input(shape=(max_nodes, max_nodes), name="adjacency")
    m_in = tf.keras.Input(shape=(max_nodes, 1), name="node_mask")

    x = x_in
    for idx, width in enumerate(hidden_dims, start=1):
        x = DenseGraphConv(width, activation="relu", dropout=dropout, name=f"graph_conv_{idx}")([x, a_in, m_in])

    x = MaskedGlobalAveragePooling1D(name="graph_gap")([x, m_in])
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="graph_phase_head")(x)
    model = tf.keras.Model(inputs=[x_in, a_in, m_in], outputs=outputs, name="dense_gnn_phase_classifier")
    return model


def build_residual_gnn_classifier(
    max_nodes: int,
    n_node_features: int = 1,
    hidden_dim: int = 64,
    n_blocks: int = 4,
    dropout: float = 0.2,
):
    tf = require_tensorflow()
    x_in = tf.keras.Input(shape=(max_nodes, n_node_features), name="node_features")
    a_in = tf.keras.Input(shape=(max_nodes, max_nodes), name="adjacency")
    m_in = tf.keras.Input(shape=(max_nodes, 1), name="node_mask")

    x = tf.keras.layers.Dense(hidden_dim, activation="relu", name="graph_input_proj")(x_in)
    for idx in range(int(n_blocks)):
        shortcut = x
        x = DenseGraphConv(hidden_dim, activation="relu", dropout=dropout, name=f"res_graph_conv_{idx + 1}_a")([x, a_in, m_in])
        x = tf.keras.layers.LayerNormalization(name=f"res_graph_ln_{idx + 1}_a")(x)
        x = DenseGraphConv(hidden_dim, activation=None, dropout=dropout, name=f"res_graph_conv_{idx + 1}_b")([x, a_in, m_in])
        x = tf.keras.layers.LayerNormalization(name=f"res_graph_ln_{idx + 1}_b")(x)
        x = tf.keras.layers.Add(name=f"res_graph_add_{idx + 1}")([shortcut, x])
        x = tf.keras.layers.Activation("relu", name=f"res_graph_relu_{idx + 1}")(x)
        if dropout > 0.0:
            x = tf.keras.layers.Dropout(dropout, name=f"res_graph_drop_{idx + 1}")(x)
        x = tf.keras.layers.Multiply(name=f"res_graph_mask_{idx + 1}")([x, m_in])

    x = MaskedGlobalAveragePooling1D(name="graph_gap")([x, m_in])
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="graph_phase_head")(x)
    model = tf.keras.Model(inputs=[x_in, a_in, m_in], outputs=outputs, name="residual_gnn_phase_classifier")
    return model


def build_dense_gin_classifier(
    max_nodes: int,
    n_node_features: int = 1,
    hidden_dims: tuple[int, int, int] = (32, 64, 128),
    dropout: float = 0.2,
    train_eps: bool = True,
):
    tf = require_tensorflow()
    x_in = tf.keras.Input(shape=(max_nodes, n_node_features), name="node_features")
    a_in = tf.keras.Input(shape=(max_nodes, max_nodes), name="adjacency")
    m_in = tf.keras.Input(shape=(max_nodes, 1), name="node_mask")

    x = x_in
    for idx, width in enumerate(hidden_dims, start=1):
        x = DenseGINConv(width, activation="relu", dropout=dropout, train_eps=train_eps, name=f"gin_conv_{idx}")([x, a_in, m_in])

    x = MaskedGlobalAveragePooling1D(name="graph_gap")([x, m_in])
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="graph_phase_head")(x)
    model = tf.keras.Model(inputs=[x_in, a_in, m_in], outputs=outputs, name="dense_gin_phase_classifier")
    return model


def build_sparse_gcn_classifier(
    n_node_features: int = 1,
    hidden_dims: tuple[int, int, int] = (32, 64, 128),
    dropout: float = 0.2,
):
    tf = require_tensorflow()
    x_in = tf.keras.Input(shape=(n_node_features,), name="node_features")
    e_in = tf.keras.Input(shape=(2,), dtype="int32", name="edge_index")
    g_in = tf.keras.Input(shape=(), dtype="int32", name="graph_index")
    c_in = tf.keras.Input(shape=(), dtype="int32", name="graph_count")

    x = x_in
    for idx, width in enumerate(hidden_dims, start=1):
        x = SparseGraphConv(width, activation="relu", dropout=dropout, name=f"sparse_graph_conv_{idx}")([x, e_in])

    x = SparseGlobalAveragePooling(name="graph_gap")([x, g_in, c_in])
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="graph_phase_head")(x)
    model = tf.keras.Model(inputs=[x_in, e_in, g_in, c_in], outputs=outputs, name="sparse_gcn_phase_classifier")
    return model


def build_sparse_residual_gnn_classifier(
    n_node_features: int = 1,
    hidden_dim: int = 64,
    n_blocks: int = 4,
    dropout: float = 0.2,
):
    tf = require_tensorflow()
    x_in = tf.keras.Input(shape=(n_node_features,), name="node_features")
    e_in = tf.keras.Input(shape=(2,), dtype="int32", name="edge_index")
    g_in = tf.keras.Input(shape=(), dtype="int32", name="graph_index")
    c_in = tf.keras.Input(shape=(), dtype="int32", name="graph_count")

    x = tf.keras.layers.Dense(hidden_dim, activation="relu", name="graph_input_proj")(x_in)
    for idx in range(int(n_blocks)):
        shortcut = x
        x = SparseGraphConv(hidden_dim, activation="relu", dropout=dropout, name=f"sparse_res_graph_conv_{idx + 1}_a")([x, e_in])
        x = tf.keras.layers.LayerNormalization(name=f"sparse_res_graph_ln_{idx + 1}_a")(x)
        x = SparseGraphConv(hidden_dim, activation=None, dropout=dropout, name=f"sparse_res_graph_conv_{idx + 1}_b")([x, e_in])
        x = tf.keras.layers.LayerNormalization(name=f"sparse_res_graph_ln_{idx + 1}_b")(x)
        x = tf.keras.layers.Add(name=f"sparse_res_graph_add_{idx + 1}")([shortcut, x])
        x = tf.keras.layers.Activation("relu", name=f"sparse_res_graph_relu_{idx + 1}")(x)
        if dropout > 0.0:
            x = tf.keras.layers.Dropout(dropout, name=f"sparse_res_graph_drop_{idx + 1}")(x)

    x = SparseGlobalAveragePooling(name="graph_gap")([x, g_in, c_in])
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="graph_phase_head")(x)
    model = tf.keras.Model(inputs=[x_in, e_in, g_in, c_in], outputs=outputs, name="sparse_residual_gnn_phase_classifier")
    return model


def build_sparse_gin_classifier(
    n_node_features: int = 1,
    hidden_dims: tuple[int, int, int] = (32, 64, 128),
    dropout: float = 0.2,
    train_eps: bool = True,
):
    tf = require_tensorflow()
    x_in = tf.keras.Input(shape=(n_node_features,), name="node_features")
    e_in = tf.keras.Input(shape=(2,), dtype="int32", name="edge_index")
    g_in = tf.keras.Input(shape=(), dtype="int32", name="graph_index")
    c_in = tf.keras.Input(shape=(), dtype="int32", name="graph_count")

    x = x_in
    for idx, width in enumerate(hidden_dims, start=1):
        x = SparseGINConv(width, activation="relu", dropout=dropout, train_eps=train_eps, name=f"sparse_gin_conv_{idx}")([x, e_in])

    x = SparseGlobalAveragePooling(name="graph_gap")([x, g_in, c_in])
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="graph_phase_head")(x)
    model = tf.keras.Model(inputs=[x_in, e_in, g_in, c_in], outputs=outputs, name="sparse_gin_phase_classifier")
    return model


def build_sparse_edge_mpnn_classifier(
    n_node_features: int = 1,
    n_edge_features: int = 5,
    hidden_dim: int = 64,
    n_blocks: int = 4,
    dropout: float = 0.2,
    edge_hidden_dim: int | None = None,
):
    tf = require_tensorflow()
    x_in = tf.keras.Input(shape=(n_node_features,), name="node_features")
    e_in = tf.keras.Input(shape=(2,), dtype="int32", name="edge_index")
    ea_in = tf.keras.Input(shape=(n_edge_features,), name="edge_attr")
    g_in = tf.keras.Input(shape=(), dtype="int32", name="graph_index")
    c_in = tf.keras.Input(shape=(), dtype="int32", name="graph_count")

    pooled = _build_sparse_edge_mpnn_backbone(
        x_in,
        e_in,
        ea_in,
        g_in,
        c_in,
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dropout=dropout,
        edge_hidden_dim=edge_hidden_dim,
    )
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="phase_head")(pooled)
    model = tf.keras.Model(inputs=[x_in, e_in, ea_in, g_in, c_in], outputs=outputs, name="sparse_edge_mpnn_phase_classifier")
    return model


def build_sparse_edge_degree_mpnn_classifier(
    n_node_features: int = 1,
    n_edge_features: int = 5,
    hidden_dim: int = 64,
    n_blocks: int = 4,
    dropout: float = 0.2,
    edge_hidden_dim: int | None = None,
):
    tf = require_tensorflow()
    x_in = tf.keras.Input(shape=(n_node_features,), name="node_features")
    e_in = tf.keras.Input(shape=(2,), dtype="int32", name="edge_index")
    ea_in = tf.keras.Input(shape=(n_edge_features,), name="edge_attr")
    g_in = tf.keras.Input(shape=(), dtype="int32", name="graph_index")
    c_in = tf.keras.Input(shape=(), dtype="int32", name="graph_count")

    pooled = _build_sparse_edge_mpnn_backbone(
        x_in,
        e_in,
        ea_in,
        g_in,
        c_in,
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dropout=dropout,
        edge_hidden_dim=edge_hidden_dim,
        message_layer_cls=SparseEdgeDegreeMessagePassing,
        use_max_readout=True,
    )
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="phase_head")(pooled)
    model = tf.keras.Model(
        inputs=[x_in, e_in, ea_in, g_in, c_in],
        outputs=outputs,
        name="sparse_edge_degree_mpnn_phase_classifier",
    )
    return model


def build_sparse_edge_mpnn_multitask_classifier(
    n_node_features: int = 1,
    n_edge_features: int = 5,
    hidden_dim: int = 64,
    n_blocks: int = 4,
    dropout: float = 0.2,
    edge_hidden_dim: int | None = None,
    aux_dim: int = 2,
):
    tf = require_tensorflow()
    x_in = tf.keras.Input(shape=(n_node_features,), name="node_features")
    e_in = tf.keras.Input(shape=(2,), dtype="int32", name="edge_index")
    ea_in = tf.keras.Input(shape=(n_edge_features,), name="edge_attr")
    g_in = tf.keras.Input(shape=(), dtype="int32", name="graph_index")
    c_in = tf.keras.Input(shape=(), dtype="int32", name="graph_count")

    pooled = _build_sparse_edge_mpnn_backbone(
        x_in,
        e_in,
        ea_in,
        g_in,
        c_in,
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dropout=dropout,
        edge_hidden_dim=edge_hidden_dim,
    )
    phase_out = tf.keras.layers.Dense(2, activation="softmax", name="phase_head")(pooled)
    aux_hidden = tf.keras.layers.Dense(hidden_dim, activation="relu", name="aux_proj")(pooled)
    aux_out = tf.keras.layers.Dense(int(aux_dim), activation=None, name="aux_head")(aux_hidden)
    model = tf.keras.Model(
        inputs=[x_in, e_in, ea_in, g_in, c_in],
        outputs={"phase_head": phase_out, "aux_head": aux_out},
        name="sparse_edge_mpnn_multitask_classifier",
    )
    return model


def build_graph_classifier(
    max_nodes: int,
    architecture: str = "dense_gcn",
    **kwargs,
):
    arch = str(architecture).strip().lower()
    if arch in {"dense_gcn", "gcn", "dense_graph_conv"}:
        return build_dense_gnn_classifier(max_nodes=max_nodes, **kwargs)
    if arch in {"residual_gcn", "res_gcn", "residual"}:
        return build_residual_gnn_classifier(max_nodes=max_nodes, **kwargs)
    if arch in {"dense_gin", "gin"}:
        return build_dense_gin_classifier(max_nodes=max_nodes, **kwargs)
    raise ValueError(f"Unsupported graph architecture: {architecture}")


def build_sparse_graph_classifier(
    architecture: str = "dense_gcn",
    **kwargs,
):
    arch = str(architecture).strip().lower()
    if arch in {"dense_gcn", "gcn", "sparse_gcn"}:
        return build_sparse_gcn_classifier(**kwargs)
    if arch in {"residual_gcn", "res_gcn", "residual", "sparse_residual_gcn"}:
        return build_sparse_residual_gnn_classifier(**kwargs)
    if arch in {"dense_gin", "gin", "sparse_gin"}:
        return build_sparse_gin_classifier(**kwargs)
    if arch in {"edge_aware_mpnn", "edge_mpnn", "mpnn"}:
        return build_sparse_edge_mpnn_classifier(**kwargs)
    if arch in {"edge_mpnn_deg", "edge_mpnn_degree", "edge_mpnn_summean"}:
        return build_sparse_edge_degree_mpnn_classifier(**kwargs)
    raise ValueError(f"Unsupported sparse graph architecture: {architecture}")


def build_sparse_multitask_graph_classifier(
    architecture: str = "edge_aware_mpnn_multitask",
    **kwargs,
):
    arch = str(architecture).strip().lower()
    if arch in {"edge_aware_mpnn_multitask", "edge_mpnn_multitask", "mpnn_multitask"}:
        return build_sparse_edge_mpnn_multitask_classifier(**kwargs)
    raise ValueError(f"Unsupported sparse multitask architecture: {architecture}")


def sparse_architecture_uses_edge_attr(architecture: str) -> bool:
    arch = str(architecture).strip().lower()
    return arch in {
        "edge_aware_mpnn",
        "edge_mpnn",
        "mpnn",
        "edge_mpnn_deg",
        "edge_mpnn_degree",
        "edge_mpnn_summean",
        "edge_aware_mpnn_multitask",
        "edge_mpnn_multitask",
        "mpnn_multitask",
    }


def sparse_architecture_is_multitask(architecture: str) -> bool:
    arch = str(architecture).strip().lower()
    return arch in {
        "edge_aware_mpnn_multitask",
        "edge_mpnn_multitask",
        "mpnn_multitask",
    }


def model_parameter_count(model) -> int:
    return int(np.sum([np.prod(weight.shape) for weight in model.trainable_weights]))
