import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import EfficientNetB0, ResNet50V2


def squeeze_excite_block(input_tensor, ratio=16):
    init = input_tensor
    filters = init.shape[-1]
    se = layers.GlobalAveragePooling2D()(init)
    se = layers.Reshape((1, 1, filters))(se)
    se = layers.Dense(filters // ratio, activation='relu',
                      kernel_initializer='he_normal', use_bias=False)(se)
    se = layers.Dense(filters, activation='sigmoid',
                      kernel_initializer='he_normal', use_bias=False)(se)
    return layers.Multiply()([init, se])


def unfreeze_model(model, num_layers=20, learning_rate=1e-5):
    base_model = model.layers[1]
    base_model.trainable = True
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False
    model.compile(optimizer=optimizers.Adam(learning_rate=learning_rate),
                  loss=model.loss, metrics=['accuracy'])
    return model


def build_model(input_shape=(224, 224, 3), num_classes=1,
                learning_rate=1e-4, backbone='efficientnet'):
    if backbone == 'resnet':
        base_model = ResNet50V2(weights='imagenet', include_top=False,
                                input_shape=input_shape)
    else:
        base_model = EfficientNetB0(weights='imagenet', include_top=False,
                                    input_shape=input_shape)
    base_model.trainable = False
    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = squeeze_excite_block(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    activation = 'sigmoid' if num_classes == 1 else 'softmax'
    outputs = layers.Dense(num_classes, activation=activation)(x)
    model = models.Model(inputs, outputs, name="Thermal_Stress_Detector")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy' if num_classes == 1 else 'categorical_crossentropy',
        metrics=['accuracy'])
    return model


def _build_rgb_branch(input_shape, imagenet_weights):
    
    inp = layers.Input(shape=input_shape, name='rgb_branch_input')
    backbone = EfficientNetB0(weights=None, include_top=False,
                               input_shape=input_shape)
    backbone.set_weights(imagenet_weights)
    backbone.trainable = False
    x = backbone(inp, training=False)
    branch_model = models.Model(inputs=inp, outputs=x, name='rgb_branch')
    return branch_model


def _build_thermal_branch(input_shape, imagenet_weights):
    
    inp = layers.Input(shape=input_shape, name='thermal_branch_input')
    backbone = EfficientNetB0(weights=None, include_top=False,
                               input_shape=input_shape)
    backbone.set_weights(imagenet_weights)
    backbone.trainable = False
    x = backbone(inp, training=False)
    branch_model = models.Model(inputs=inp, outputs=x, name='thermal_branch')
    return branch_model


def build_dual_stream_model(input_shape=(224, 224, 3), num_classes=1,
                             learning_rate=1e-4):
    

    ref = EfficientNetB0(weights='imagenet', include_top=False,
                          input_shape=input_shape)
    imagenet_weights = ref.get_weights()
    del ref

    rgb_branch = _build_rgb_branch(input_shape, imagenet_weights)
    thermal_branch = _build_thermal_branch(input_shape, imagenet_weights)
    rgb_branch.trainable = False
    thermal_branch.trainable = False

    input_rgb = layers.Input(shape=input_shape, name='rgb_input')
    input_thermal = layers.Input(shape=input_shape, name='thermal_input')

    x1 = rgb_branch(input_rgb, training=False)
    x1 = layers.GlobalAveragePooling2D(name='gap_rgb')(x1)

    x2 = thermal_branch(input_thermal, training=False)
    x2 = squeeze_excite_block(x2)
    x2 = layers.GlobalAveragePooling2D(name='gap_thermal')(x2)

    concatenated = layers.Concatenate()([x1, x2])
    x = layers.Dense(256, activation='relu')(concatenated)
    x = layers.Dropout(0.5)(x)
    activation = 'sigmoid' if num_classes == 1 else 'softmax'
    outputs = layers.Dense(num_classes, activation=activation)(x)

    model = models.Model(inputs=[input_rgb, input_thermal], outputs=outputs,
                         name="Dual_Stream_Fusion")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy' if num_classes == 1 else 'categorical_crossentropy',
        metrics=['accuracy']
    )
    return model