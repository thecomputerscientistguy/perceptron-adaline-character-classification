from pathlib import Path
import random
import math
import copy
import numpy as np


class Perceptron:

    def __init__(self):

        self.number_of_input_neurons = 63
        self.number_of_output_neurons = 7

        self.epoch_number = 200
        self.learning_rate = 0.02
        self.threshold = 0.25

        self.base_path = Path(__file__).resolve().parent.parent
        self.train_path = self.base_path / "data" / "train"
        self.test_path = self.base_path / "data" / "test"


        self.read_data_function()
        self.convert_data_function()


        # random initialization
        random_weight_template = [
            random.uniform(-1,1)
            for _ in range(self.number_of_input_neurons + 1)
        ]


        self.weights = [
            random_weight_template.copy()
            for _ in range(self.number_of_output_neurons)
        ]


        self.current_epoch = 0


        # Train once
        self.train_model()


        print("*" * 60)

        print(
            f"Training finished after {self.current_epoch} epochs"
        )


        # Evaluate final model
        self.evaluate_model(
            self.train_inputs,
            "training"
        )


        self.evaluate_model(
            self.test_inputs,
            "test"
        )

        print("*" * 60)

    def read_data_function(self):

        filenames = [
            f"{letter}{number}.txt"
            for letter in ["A","B","C","D","E","J","K"]
            for number in range(1,4)
        ]


        self.flattened_list_train = []

        for filename in filenames:

            with open(self.train_path / filename, "r") as file:
                self.flattened_list_train.append(
                    [
                        line.strip()
                        for line in file.readlines()
                    ]
                )


        self.flattened_list_test = []


        for filename in filenames:

            with open(self.test_path / filename, "r") as file:
                self.flattened_list_test.append(
                    [
                        line.strip()
                        for line in file.readlines()
                    ]
                )

    def convert_data_function(self):
        self.train_inputs = []
        self.test_inputs = []

        # Convert training data
        for raw_data in self.flattened_list_train:
            converted_list = []

            for line in raw_data:
                converted_list.extend([1 if char == "#" else -1 for char in line])

            # Add bias neuron
            converted_list.append(1)

            self.train_inputs.append(converted_list)


        # Convert test data (noisy characters handled here)
        for raw_data in self.flattened_list_test:
            converted_list = []

            for line in raw_data:
                converted_list.extend([1 if char != "." else -1 for char in line])

            # Add bias neuron
            converted_list.append(1)

            self.test_inputs.append(converted_list)

    def train_model(self):

        for epoch in range(self.epoch_number):


            for data_index in range(len(self.train_inputs)):


                for neuron_index in range(self.number_of_output_neurons):


                    y_in = np.dot(
                        np.array(self.train_inputs[data_index]),
                        self.weights[neuron_index]
                    )


                    if math.floor(data_index / 3) == neuron_index:
                        target = 1
                    else:
                        target = -1



                    if y_in > self.threshold:
                        y = 1

                    elif y_in < -self.threshold:
                        y = -1

                    else:
                        y = 0



                    if target != y:


                        delta = target * self.learning_rate


                        for k in range(
                            len(self.weights[neuron_index])
                        ):

                            self.weights[neuron_index][k] += (
                                self.train_inputs[data_index][k]
                                *
                                delta
                            )


            self.current_epoch = epoch + 1


            print(
                f"Epoch {self.current_epoch} completed"
            )

    def evaluate_model(self, data, name):

        mistakes = 0


        for i in range(len(data)):


            target = [-1] * self.number_of_output_neurons

            target[math.floor(i / 3)] = 1



            outputs = []


            for neuron in range(
                self.number_of_output_neurons
            ):


                y_in = np.dot(
                    np.array(data[i]),
                    self.weights[neuron]
                )


                outputs.append(y_in)



            prediction = [-1] * self.number_of_output_neurons

            prediction[np.argmax(outputs)] = 1



            if prediction != target:

                mistakes += 1



        error_rate = (
            mistakes / len(data)
        ) * 100



        print(
            f"{name} error rate = {error_rate}%"
        )

if __name__ == "__main__":
    model = Perceptron()