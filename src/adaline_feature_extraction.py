from pathlib import Path
import math

import numpy as np


# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data"


class AdalineFeatureExtraction:

    def __init__(self):

        # -----------------------------
        # Network configuration
        # -----------------------------

        self.number_of_input_neurons = 16
        self.number_of_output_neurons = 7

        self.epoch_number = 2000
        self.learning_rate = 0.001
        self.threshold = 0


        # -----------------------------
        # Load data
        # -----------------------------

        self.read_data_function()
        self.convert_data_function()



        # -----------------------------
        # Initialize weights
        # -----------------------------

        self.weights = self.initialize_weights()



        # -----------------------------
        # Train model
        # -----------------------------

        self.train_model()



        print("*" * 60)

        print(
            f"Training finished after {self.current_epoch} epochs"
        )



        # -----------------------------
        # Final evaluation
        # -----------------------------

        self.evaluate_model(
            self.train_inputs,
            "Training"
        )


        self.evaluate_model(
            self.test_inputs,
            "Noisy test"
        )

        print("*" * 60)



    def initialize_weights(self):

        return [
            [0] * (self.number_of_input_neurons + 1)
            for _ in range(self.number_of_output_neurons)
        ]



    # --------------------------------------------------
    # Dataset loading
    # --------------------------------------------------

    def read_data_function(self):

        self.flattened_list_train = []

        self.flattened_list_test = []


        train_path = DATA_PATH / "train"

        test_path = DATA_PATH / "test"



        for file in sorted(train_path.glob("*.txt")):

            with open(file, "r") as f:

                self.flattened_list_train.append(
                    [
                        line.strip()
                        for line in f.readlines()
                    ]
                )



        for file in sorted(test_path.glob("*.txt")):

            with open(file, "r") as f:

                self.flattened_list_test.append(
                    [
                        line.strip()
                        for line in f.readlines()
                    ]
                )



        print(
            f"Loaded {len(self.flattened_list_train)} training samples"
        )

        print(
            f"Loaded {len(self.flattened_list_test)} testing samples"
        )
    # --------------------------------------------------
    # Feature extraction
    # --------------------------------------------------

    def convert_data_function(self):

        self.train_inputs = []
        self.test_inputs = []



        # -----------------------------
        # Training data
        # -----------------------------

        for raw_data in self.flattened_list_train:

            feature_vector = []

            binary_image = []


            # Convert image to binary values
            for line in raw_data:

                binary_image.extend(
                    [
                        1 if char == "#" else 0
                        for char in line
                    ]
                )



            # -----------------------------
            # Row features
            # -----------------------------

            for row in range(9):

                row_count = 0

                for column in range(7):

                    index = column + (row * 7)

                    if binary_image[index] == 1:

                        row_count += 1


                feature_vector.append(row_count)



            # -----------------------------
            # Column features
            # -----------------------------

            column_counts = [0] * 7


            for row in range(9):

                for column in range(7):

                    index = column + (row * 7)

                    if binary_image[index] == 1:

                        column_counts[column] += 1



            feature_vector.extend(column_counts)



            # Bias
            feature_vector.append(1)



            self.train_inputs.append(feature_vector)




        # -----------------------------
        # Noisy test data
        # -----------------------------

        for raw_data in self.flattened_list_test:


            feature_vector = []

            binary_image = []



            # Noisy characters are treated as pixels
            for line in raw_data:

                binary_image.extend(
                    [
                        1 if char != "." else 0
                        for char in line
                    ]
                )



            # Row features

            for row in range(9):

                row_count = 0


                for column in range(7):

                    index = column + (row * 7)


                    if binary_image[index] == 1:

                        row_count += 1



                feature_vector.append(row_count)




            # Column features

            column_counts = [0] * 7


            for row in range(9):

                for column in range(7):

                    index = column + (row * 7)


                    if binary_image[index] == 1:

                        column_counts[column] += 1



            feature_vector.extend(column_counts)



            # Bias

            feature_vector.append(1)



            self.test_inputs.append(feature_vector)




        print(
            f"Training feature vectors: {len(self.train_inputs)}"
        )

        print(
            f"Testing feature vectors: {len(self.test_inputs)}"
        )

        print(
            f"Feature vector size: {len(self.train_inputs[0])}"
        )
    # --------------------------------------------------
    # Train and evaluate on noisy test data
    # --------------------------------------------------

    def train_model(self):

        self.current_epoch = 0


        for epoch in range(self.epoch_number):


            # -----------------------------
            # Training
            # -----------------------------

            for data_index in range(len(self.train_inputs)):


                for neuron_index in range(self.number_of_output_neurons):


                    y_in = np.dot(
                        np.array(self.train_inputs[data_index]),
                        np.array(self.weights[neuron_index])
                    )



                    if math.floor(data_index / 3) == neuron_index:
                        target = 1
                    else:
                        target = -1



                    # ADALINE update rule

                    error = target - y_in


                    for k in range(len(self.weights[neuron_index])):

                        self.weights[neuron_index][k] += (
                            self.learning_rate
                            *
                            error
                            *
                            self.train_inputs[data_index][k]
                        )



            self.current_epoch = epoch + 1



            # optional training progress

            if (epoch + 1) % 100 == 0:

                print(
                    f"Epoch {epoch+1}/{self.epoch_number}"
                )
                
    def evaluate_model(self, dataset, name):

        mistakes = 0


        for i in range(len(dataset)):


            target = [-1] * self.number_of_output_neurons

            target[math.floor(i / 3)] = 1



            outputs = []


            for neuron in range(self.number_of_output_neurons):

                y_in = np.dot(
                    np.array(dataset[i]),
                    np.array(self.weights[neuron])
                )

                outputs.append(y_in)



            prediction = [-1] * self.number_of_output_neurons

            prediction[np.argmax(outputs)] = 1



            if prediction != target:

                mistakes += 1



        error_rate = (
            mistakes / len(dataset)
        ) * 100



        accuracy = 100 - error_rate


        print(
            f"{name} accuracy: {accuracy}%"
        )

        print(
            f"{name} error rate: {error_rate}%"
        )
        
if __name__ == "__main__":

    model = AdalineFeatureExtraction()