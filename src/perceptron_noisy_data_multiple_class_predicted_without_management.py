import math
import numpy as np
from pathlib import Path

class Perceptron():
    def __init__(self):

        self.number_of_input_neurons = 63
        self.number_of_output_neurons = 7

        self.epoch_number = 150
        self.threshold = 0
        self.learning_rate = 0.001
        self.perform_test_every_this_epoch = 1
        PROJECT_ROOT = Path(__file__).resolve().parent.parent
        DATA_PATH = PROJECT_ROOT / "data"
        self.data_path = DATA_PATH


        # Read and preprocess data
        self.read_data_function()
        self.convert_data_function()


        # Initialize weights
        self.zero_weight_template = [
            0
        ] * (self.number_of_input_neurons + 1)


        self.weights = [
            self.zero_weight_template.copy()
            for _ in range(self.number_of_output_neurons)
        ]


        self.current_epoch = 0


        # Train model
        self.train_model()


        print("-" * 70)

        print(
            f"Training finished after {self.current_epoch} epochs"
        )


        # Test final model
        self.test_model()


        print("-" * 70)


    # pre processing section
    def read_data_function(self):

        self.flattened_list_train = []
        self.flattened_list_test = []


        train_folder = self.data_path / "train"
        test_folder = self.data_path / "test"


        # -----------------------------
        # Load training samples
        # -----------------------------

        for file in sorted(train_folder.glob("*.txt")):

            with open(file, "r") as f:

                self.flattened_list_train.append(
                    [
                        line.strip()
                        for line in f.readlines()
                    ]
                )



        # -----------------------------
        # Load testing samples
        # -----------------------------

        for file in sorted(test_folder.glob("*.txt")):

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

    def convert_data_function(self):

        self.train_inputs = []
        self.test_inputs = []


        # Training data

        for raw_data in self.flattened_list_train:

            vector = []


            for line in raw_data:

                vector.extend(
                    [
                        1 if char == "#" else -1
                        for char in line
                    ]
                )


            vector.append(1)   # bias

            self.train_inputs.append(vector)



        # Test data

        for raw_data in self.flattened_list_test:

            vector = []


            for line in raw_data:

                vector.extend(
                    [
                        1 if char != "." else -1
                        for char in line
                    ]
                )


            vector.append(1)

            self.test_inputs.append(vector)

    def train_model(self):

        self.current_epoch = 0


        for epoch in range(self.epoch_number):


            # -----------------------------
            # Training phase
            # -----------------------------

            for data_index in range(len(self.train_inputs)):


                for neuron_index in range(self.number_of_output_neurons):


                    y_in = np.dot(
                        np.array(self.train_inputs[data_index]),
                        self.weights[neuron_index]
                    )


                    # target
                    if math.floor(data_index / 3) == neuron_index:
                        target = 1
                    else:
                        target = -1



                    # activation
                    if y_in > self.threshold:
                        output = 1

                    elif y_in < -self.threshold:
                        output = -1

                    else:
                        output = 0



                    # perceptron update

                    if target != output:


                        delta = (
                            target *
                            self.learning_rate
                        )


                        self.weights[neuron_index] = [

                            self.weights[neuron_index][k]
                            +
                            self.train_inputs[data_index][k] * delta

                            for k in range(
                                len(self.weights[neuron_index])
                            )

                        ]



            # -----------------------------
            # Training accuracy
            # -----------------------------

            mistakes = 0


            for i in range(len(self.train_inputs)):


                target = [-1] * self.number_of_output_neurons

                target[math.floor(i/3)] = 1


                outputs = []


                for neuron in range(self.number_of_output_neurons):

                    y = np.dot(
                        np.array(self.train_inputs[i]),
                        self.weights[neuron]
                    )

                    outputs.append(y)



                prediction = [-1] * self.number_of_output_neurons

                prediction[np.argmax(outputs)] = 1



                if prediction != target:

                    mistakes += 1



            error_rate = (
                mistakes /
                len(self.train_inputs)
            ) * 100



            print(
                f"Epoch {epoch+1}: "
                f"Training error = {error_rate}%"
            )



            self.current_epoch = epoch + 1



            if error_rate == 0:

                break

    def test_model(self):

        mistakes = 0


        for i in range(len(self.test_inputs)):


            target = [-1] * self.number_of_output_neurons

            target[math.floor(i/3)] = 1



            outputs = []


            for neuron in range(self.number_of_output_neurons):


                y = np.dot(
                    np.array(self.test_inputs[i]),
                    self.weights[neuron]
                )


                outputs.append(y)



            prediction = [-1] * self.number_of_output_neurons

            prediction[np.argmax(outputs)] = 1



            if prediction != target:

                mistakes += 1



        error_rate = (
            mistakes /
            len(self.test_inputs)
        ) * 100



        print(
            f"Final test error = {error_rate}%"
        )


if __name__ == '__main__':
    model = Perceptron()