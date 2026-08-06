import math
from pathlib import Path

import numpy as np


# Find project root automatically
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data"


class Adaline:

    def __init__(self):

        # Dataset location
        self.data_path = DATA_PATH

        # Network configuration
        self.number_of_input_neurons = 63
        self.number_of_output_neurons = 7

        # Training parameters
        self.epoch_number = 500
        self.learning_rate = 0.02
        self.threshold = 0
        self.perform_test_every_this_epoch = 1


        # Load and preprocess data
        self.read_data_function()
        self.convert_data_function()


        # Initialize weights
        self.weight_template = [
            0
        ] * (self.number_of_input_neurons + 1)


        self.weights = [
            self.weight_template.copy()
            for _ in range(self.number_of_output_neurons)
        ]


        # Training control
        self.current_epoch = 0


        # Train using training data
        self.train_and_test_model()



        print("*" * 60)
        print(
            f"Training finished after {self.current_epoch} epochs"
        )

        print("*" * 60)



    # --------------------------------------------------
    # Data loading
    # --------------------------------------------------

    def read_data_function(self):

        self.flattened_list_train = []
        self.flattened_list_test = []


        train_folder = self.data_path / "train"
        test_folder = self.data_path / "test"


        # Load training samples
        for file in sorted(train_folder.glob("*.txt")):

            with open(file, "r") as f:
                lines = f.readlines()


            self.flattened_list_train.append(
                [line.strip() for line in lines]
            )



        # Load testing samples
        for file in sorted(test_folder.glob("*.txt")):

            with open(file, "r") as f:
                lines = f.readlines()


            self.flattened_list_test.append(
                [line.strip() for line in lines]
            )


        print(
            f"Loaded {len(self.flattened_list_train)} training samples"
        )

        print(
            f"Loaded {len(self.flattened_list_test)} testing samples"
        )

    # --------------------------------------------------
    # Data preprocessing
    # --------------------------------------------------

    def convert_data_function(self):

        self.train_inputs = []
        self.test_inputs = []


        # -----------------------------
        # Convert training data
        # -----------------------------

        for raw_data in self.flattened_list_train:

            converted_list = []

            for line in raw_data:

                converted_list.extend(
                    [
                        1 if char == "#" else -1
                        for char in line
                    ]
                )


            # Add bias
            converted_list.append(1)


            self.train_inputs.append(converted_list)



        # -----------------------------
        # Convert noisy test data
        # -----------------------------

        for raw_data in self.flattened_list_test:

            converted_list = []

            for line in raw_data:

                converted_list.extend(
                    [
                        1 if char != "." else -1
                        for char in line
                    ]
                )


            # Add bias
            converted_list.append(1)


            self.test_inputs.append(converted_list)



        print(
            f"Training vectors created: {len(self.train_inputs)}"
        )

        print(
            f"Testing vectors created: {len(self.test_inputs)}"
        )
    # --------------------------------------------------
    # Training and evaluation on test data
    # --------------------------------------------------
    def train_and_test_model(self):

        self.current_epoch = 0


        for epoch in range(self.epoch_number):


            # =====================================
            # Training phase
            # =====================================

            for data_index in range(len(self.train_inputs)):


                for neuron_index in range(self.number_of_output_neurons):


                    # Calculate output
                    y_in = sum(
                        [
                            a * b
                            for a, b in zip(
                                self.train_inputs[data_index],
                                self.weights[neuron_index]
                            )
                        ]
                    )



                    # Target value
                    if math.floor(data_index / 3) == neuron_index:

                        target = 1

                    else:

                        target = -1



                    # ADALINE update rule
                    delta = (
                        target - y_in
                    ) * self.learning_rate



                    delta_weights = [

                        element * delta

                        for element in self.train_inputs[data_index]

                    ]



                    self.weights[neuron_index] = [

                        self.weights[neuron_index][k]
                        +
                        delta_weights[k]

                        for k in range(len(delta_weights))

                    ]



            # =====================================
            # Training accuracy evaluation
            # =====================================

            mistakes = 0


            for i in range(len(self.train_inputs)):


                target = [-1] * self.number_of_output_neurons

                target[math.floor(i / 3)] = 1



                outputs = []


                for j in range(self.number_of_output_neurons):


                    y_in = np.dot(
                        np.array(self.train_inputs[i]),
                        self.weights[j]
                    )


                    outputs.append(y_in)



                # Winner takes all
                prediction = [-1] * self.number_of_output_neurons

                prediction[np.argmax(outputs)] = 1



                if prediction != target:

                    mistakes += 1



            train_error = (
                mistakes / len(self.train_inputs)
            ) * 100



            print(
                f"Epoch {epoch + 1}: "
                f"Training error = {train_error}%"
            )



            self.current_epoch = epoch + 1



            # optional early stopping
            if train_error == 0:

                break



        # =====================================
        # Final testing phase
        # =====================================

        mistakes = 0


        for i in range(len(self.test_inputs)):


            target = [-1] * self.number_of_output_neurons

            target[math.floor(i / 3)] = 1



            outputs = []


            for j in range(self.number_of_output_neurons):


                y_in = np.dot(
                    np.array(self.test_inputs[i]),
                    self.weights[j]
                )


                outputs.append(y_in)



            prediction = [-1] * self.number_of_output_neurons

            prediction[np.argmax(outputs)] = 1



            if prediction != target:

                mistakes += 1



        test_error = (
            mistakes / len(self.test_inputs)
        ) * 100



        print("*" * 60)

        print(
            f"Final test error = {test_error}%"
        )

        print("*" * 60)

if __name__ == "__main__":
    model = Adaline()