import math
import numpy as np
from pathlib import Path

class Perceptron():

    def __init__(self):

        self.number_of_input_neurons = 63
        self.number_of_output_neurons = 7

        self.epoch_number = 150
        self.threshold = 0.4
        self.perform_test_every_this_epoch = 1

        self.learning_rates = [
            0.02,
            0.1,
            0.3,
            0.5
        ]


        PROJECT_ROOT = Path(__file__).resolve().parent.parent
        self.data_path = PROJECT_ROOT / "data"


        # Load and convert data once
        self.read_data_function()
        self.convert_data_function()


        self.best_error_rates = []


        # Experiment 1:
        # Compare learning rates on test data

        for lr in self.learning_rates:

            print(
                f"\nTesting learning rate = {lr}"
            )

            self.learning_rate = lr

            self.initialize_weights()

            best_error, best_epoch = self.train(
                validation="test"
            )


            self.best_error_rates.append(best_error)


            print(
                f"Best test error: {best_error}% "
                f"at epoch {best_epoch}"
            )


        print("*" * 70)


        # Experiment 2:
        # Compare convergence speed on training data

        for lr in self.learning_rates:

            print(
                f"\nTraining convergence test "
                f"learning rate = {lr}"
            )

            self.learning_rate = lr

            self.initialize_weights()

            self.train(
                validation="train"
            )

    def initialize_weights(self):

        self.weights = [
            np.zeros(self.number_of_input_neurons + 1)
            for _ in range(self.number_of_output_neurons)
        ]                     

    # pre processing section
    def read_data_function(self):

        self.flattened_list_train = []
        self.flattened_list_test = []


        train_folder = self.data_path / "train"
        test_folder = self.data_path / "test"


        for file in sorted(train_folder.glob("*.txt")):

            with open(file, "r") as f:
                self.flattened_list_train.append(
                    [
                        line.strip()
                        for line in f.readlines()
                    ]
                )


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
        # here we take the flattened txt file and turn it into a viable data vector that can be used in our
        # neural network
        self.train_inputs = []
        self.test_inputs = []
        for raw_data in self.flattened_list_train:
            self.converted_list = []
            for i in range(len(raw_data)):
                self.converted_list.extend([1 if char == "#" else -1 for char in raw_data[i]])

            # adding bias to the end of each data to make our work easy
            self.converted_list.extend([1])

            # finally adding the data to the list of datas
            self.train_inputs.append(self.converted_list)

        # here you can choose the rules of engagement, when facing noisy data here we just treat them as
        # normal datas and replace the noisy charecters to zero just like when we get dot
        for raw_data in self.flattened_list_test:
            self.converted_list = []
            for i in range(len(raw_data)):
                self.converted_list.extend([1 if char != "." else -1 for char in raw_data[i]])

            # adding bias to the end of each data to make our work easy
            self.converted_list.extend([1])

            # finally adding the data to the list of datas
            self.test_inputs.append(self.converted_list)

    # training and computing error rate on test data
    def train(self, validation="train"):

        best_error = 100
        best_epoch = 0

        for epoch in range(self.epoch_number):

            # -----------------------------
            # Training
            # -----------------------------

            for data_index, sample in enumerate(self.train_inputs):

                for neuron_index in range(self.number_of_output_neurons):

                    y_in = np.dot(
                        sample,
                        self.weights[neuron_index]
                    )


                    target = (
                        1
                        if math.floor(data_index / 3) == neuron_index
                        else -1
                    )


                    if y_in > self.threshold:
                        output = 1

                    elif y_in < -self.threshold:
                        output = -1

                    else:
                        output = 0


                    if output != target:

                        self.weights[neuron_index] += (
                            self.learning_rate *
                            target *
                            np.array(sample)
                        )


            # -----------------------------
            # Evaluation
            # -----------------------------

            if validation == "train":

                error = self.evaluate(
                    self.train_inputs
                )

            else:

                error = self.evaluate(
                    self.test_inputs
                )


            print(
                f"Epoch {epoch+1}: "
                f"{validation} error = {error}%"
            )


            if error < best_error:

                best_error = error
                best_epoch = epoch + 1


            if error == 0:
                break


        return best_error, best_epoch



    def evaluate(self, dataset):

        mistakes = 0


        for i, sample in enumerate(dataset):

            target = [-1] * self.number_of_output_neurons

            target[math.floor(i / 3)] = 1


            outputs = []


            for neuron in range(self.number_of_output_neurons):

                y = np.dot(
                    sample,
                    self.weights[neuron]
                )

                outputs.append(y)


            prediction = [-1] * self.number_of_output_neurons

            prediction[np.argmax(outputs)] = 1


            if prediction != target:
                mistakes += 1



        return (
            mistakes /
            len(dataset)
        ) * 100



    def test_model(self):

        error_rate = self.evaluate(
            self.test_inputs
        )


        print(
            f"Test error = {error_rate}%"
        )


        return error_rate
    
if __name__ == '__main__':
    model = Perceptron()