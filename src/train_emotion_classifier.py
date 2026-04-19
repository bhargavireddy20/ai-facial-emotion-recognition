from tensorflow.keras.callbacks import CSVLogger, ModelCheckpoint, EarlyStopping
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from models.cnn import mini_XCEPTION
from utils.datasets import DataManager
from utils.datasets import split_data
from utils.preprocessor import preprocess_input

# training parameters
batch_size = 32
num_epochs = 100
input_shape = (64, 64, 1)
validation_split = 0.2
verbose = 1
num_classes = 7
patience = 50

# model save location
base_path = '../trained_models/emotion_models/'

# improved data augmentation
data_generator = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2]
)

# build model
model = mini_XCEPTION(input_shape, num_classes)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

datasets = ['fer2013']

for dataset_name in datasets:

    print("Training dataset:", dataset_name)

    # callbacks
    log_file_path = base_path + dataset_name + '_emotion_training.log'
    csv_logger = CSVLogger(log_file_path, append=False)

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=patience
    )

    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.1,
        patience=int(patience / 4),
        verbose=1
    )

    trained_models_path = base_path + dataset_name + '_mini_XCEPTION'

    model_names = trained_models_path + '.{epoch:02d}-{val_accuracy:.2f}.hdf5'

    model_checkpoint = ModelCheckpoint(
        model_names,
        monitor='val_loss',
        verbose=1,
        save_best_only=True
    )

    callbacks = [model_checkpoint, csv_logger, early_stop, reduce_lr]

    # load dataset
    data_loader = DataManager(dataset_name, image_size=input_shape[:2])

    faces, emotions = data_loader.get_data()

    faces = preprocess_input(faces)

    num_samples, num_classes = emotions.shape

    # split dataset
    train_data, val_data = split_data(faces, emotions, validation_split)

    train_faces, train_emotions = train_data

    # class weights for balancing dataset
    class_weight = {
        0: 1.2,   # angry
        1: 4.0,   # disgust (very rare)
        2: 1.3,   # fear
        3: 0.9,   # happy
        4: 1.1,   # sad
        5: 1.4,   # surprise
        6: 0.8    # neutral
    }

    # train model
    model.fit(
        data_generator.flow(train_faces, train_emotions, batch_size=batch_size),
        steps_per_epoch=len(train_faces) // batch_size,
        epochs=num_epochs,
        verbose=verbose,
        callbacks=callbacks,
        validation_data=val_data,
        class_weight=class_weight
    )