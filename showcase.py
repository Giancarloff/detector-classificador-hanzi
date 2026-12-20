
"""A random ideogram will be chosen for a model picked by
the user and the result will be shown!"""

import torch
import random

import run_cnn

from CNN import Net
from torchvision.transforms.functional import to_pil_image


def run_net(model, batch_s):

    if isinstance(model, Net):

        output = run_cnn.custom_eval(model, batch_s)

        images, labels, predictions, confidence = output

        classes = run_cnn.test_dataset.classes

        for i in range(len(labels)):

            expected = classes[labels[i].item()]
            predicted = classes[predictions[i].item()]

            print(f"\nExpected:   {expected}")
            print(f"Prediction: {predicted}")
            print(f"Confidence: {confidence[i].item():.2%}")

            print(f"Correct: {expected == predicted}")

            # Display image
            image = to_pil_image(images[i])

            # image.show()

    else:
        print("Model error")


while True:

    model_s = input("\nSelect model (C10/ C100 / exit): ")

    match model_s:

        case "C10":

            model = Net(
                num_classes=len(run_cnn.test_dataset.classes)
            )

            checkpoint = torch.load(
                "best_cnn_10.pth",
                map_location=run_cnn.DEVICE,
                weights_only=True
            )

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            model.to(run_cnn.DEVICE)
            model.eval()

        case "C100":

            model = Net(
                num_classes=len(run_cnn.test_dataset.classes)
            )

            checkpoint = torch.load(
                "best_cnn_100.pth",
                map_location=run_cnn.DEVICE,
                weights_only=True
            )

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            model.to(run_cnn.DEVICE)
            model.eval()

        case "exit":
            break

        case _:
            model = None
            print("Invalid model")
            continue

    while model:

        test = input("\nSelect test (s / m / back): ")

        match test:

            case "s":
                run_net(model, 1)

            case "m":
                num = input("num of tests (< 10): ")
                if int(num) < 10:
                    run_net(model,int(num))
                else:
                    continue

            case "back":
                model = None

            case _:
                print("Invalid test")
