import PIL.Image as pil
import numpy as np
from PIL import Image, ImageDraw
import time

def generate_vehicle_image(width=200, height=200):

    image = Image.new("L", (width, height), color=255)
    draw = ImageDraw.Draw(image)
    draw.rectangle([50, 50, 150, 150], fill=0)
    return np.array(image)

def remove_background(image_array):

    return np.where(image_array < 255, image_array, 0)

def apply_poisson_noise(image, lambda_value):
    image = np.asarray(image)
    noisy_image = np.random.poisson(lambda_value * image) / lambda_value
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    return noisy_image

def monte_carlo_area_estimation(image_array, sample_count):

    height, width = image_array.shape
    samples_x = np.random.randint(0, width, sample_count)
    samples_y = np.random.randint(0, height, sample_count)
    sampled_pixels = image_array[samples_y, samples_x]
    object_pixel_count = np.sum(sampled_pixels > 0)
    total_area = width * height
    estimated_area = (object_pixel_count / sample_count) * total_area
    return estimated_area


def exact_area(image_array):
    return np.sum(image_array > 0)

car = Image.open("autko.png")
M, N = car.size[0], car.size[1]
carImage = Image.new("L", (M*2, N*2), 0)
carImage.paste(car, (int(M/2), int(N/2)), car)
pil.Image.save(carImage, "car.jpg")

iValues = np.arange(-8, 8, 1)
lambdaValues = 2. ** iValues
images = []
i = 1

for lambdaValue in lambdaValues:
    img = apply_poisson_noise(carImage, lambdaValue)
    images.append(img)
    img_pil = Image.fromarray(img)
    pil.Image.save(img_pil, f"car{i}.jpg")

    i += 1

areas = []
i = 0
for image in images:
    area = [0., 0., 0., 0., 0.]
    area[0] = iValues[i]
    area[1] = lambdaValues[i]
    area[2] = monte_carlo_area_estimation(image, 1000)
    area[3] = monte_carlo_area_estimation(image, 10000)
    area[4] = monte_carlo_area_estimation(image, 100000)
    areas.append(area)
    i +=1
print(*areas, sep="\n")
print(exact_area(np.asarray(carImage)))

start = time.time()
monte_carlo_area_estimation(np.asarray(carImage), 1000)
stop = time.time()
print(stop - start)

start = time.time()
monte_carlo_area_estimation(np.asarray(carImage), 10000)
stop = time.time()
print(stop - start)

start = time.time()
monte_carlo_area_estimation(np.asarray(carImage), 10000)
stop = time.time()
print(stop - start)

start = time.time()
monte_carlo_area_estimation(np.asarray(carImage), 100000)
stop = time.time()
print(stop - start)




