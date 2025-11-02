from glob import glob
from os.path import join, basename

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def create_dataset(images, labels):
    images_data = []
    labels_data = []

    for image in range(len(images)):
        temp = cv2.imread(images[image], 0)/255
        temp = cv2.resize(temp, (100, 100), interpolation = cv2.INTER_CUBIC)
        # print(type(temp))
        # print(temp.shape)
        images_data.append(temp)
        # labels_data.append(labels[image])

    images_data = np.array(images_data)
    # labels_data = np.array(labels_data)

    return images_data

# data_path = "dataset\SOCOFing\Real"
# image_data = np.array(glob(join(data_path, '*.bmp')))
# label_data = np.array([int(basename(img).split('_')[0]) for img in image_data])

# print(len(image_data))
# print(len(label_data))

# img_train_val, img_test, label_train_val, label_test = train_test_split(image_data, label_data, test_size = 0.15)
# img_train, img_val, label_train, label_val = train_test_split(img_train_val, label_train_val, test_size = 0.15)

# print("Train: ", img_train.shape, label_train.shape)
# print("Val: ", img_val.shape, label_val.shape)
# print("Test: ", img_test.shape, label_test.shape)

# print("Train: ", img_train.shape, label_train.shape)
# print("Val: ", img_val.shape, label_val.shape)
# print("Test: ", img_test.shape, label_test.shape)

'''
Display FingerPrint images
'''
# person_id = 212
# custom_data = [img for img in image_data if int(basename(img).split('_')[0]) == person_id]
#
# fig, axs = plt.subplots(2,5, figsize=(15, 6), facecolor='w', edgecolor='k')
# fig.subplots_adjust(hspace = .5, wspace=.001)
# axs = axs.ravel()

# for i in range(len(custom_data)):
#     img = cv2.imread(custom_data[i], 0)
#     img = img/255
#     axs[i].imshow(img)
#
#     title = str(((custom_data[i]).split('\\')[-1]).split('.')[0])
#     axs[i].set_title(title)
#
# plt.show()
#
# fig, axs = plt.subplots(2, 5, figsize=(15, 6), facecolor='w', edgecolor='k')
# fig.subplots_adjust(hspace=.5, wspace=.001)
# axs = axs.ravel()

# for i in range(len(custom_data)):
#     img = cv2.imread(custom_data[i], 0)
#     img = cv2.resize(img, (100, 100))
#     img = img / 255
#     axs[i].imshow(img)
#
#     title = str(((custom_data[i]).split('\\')[-1]).split('.')[0])
#     axs[i].set_title(title)
#
# plt.show()

# train_images, train_labels = create_dataset(img_train, label_train)
# test_images, test_labels = create_dataset(img_test, label_test)
# validation_images, validation_labels = create_dataset(img_val, label_val)
#
# print(train_images.shape, train_labels.shape)
# print(test_images.shape, test_labels.shape)
# print(validation_images.shape, validation_labels.shape)

# create_dataset(img_train, label_train)

# data = []
# for i in range(2):
#     image = cv2.imread(custom_data[i], 0)/255
#     # print(image.shape)
#     data.append(image)
#
# data = np.array(data)
# print(data[0])

