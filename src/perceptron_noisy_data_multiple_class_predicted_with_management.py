from pathlib import Path
import math
import numpy as np

class Perceptron():

    def __init__(self):

        self.number_of_input_neurons = 63
        self.number_of_output_neurons = 7

        self.epoch_number = 150
        self.threshold = 0
        self.learning_rate = 0.001
        self.perform_test_every_this_epoch = 1


        # paths
        self.base_path = Path(__file__).resolve().parent.parent
        self.train_path = self.base_path / "data" / "train"
        self.test_path = self.base_path / "data" / "test"


        # load and preprocess data
        self.read_data_function()
        self.convert_data_function()


        # initialize weights with zeros
        self.weights = [
            [
                0 for _ in range(self.number_of_input_neurons + 1)
            ]
            for _ in range(self.number_of_output_neurons)
        ]


        # training control
        self.finish_flag = 0
        self.current_epoch = 0


        # train using training data
        self.train_and_test_model()


        print("-" * 70)
        print(
            f"Training finished after {self.current_epoch} epochs"
        )


        print("-" * 70)

    def read_data_function(self):

        filenames = [
            f"{letter}{number}.txt"
            for letter in ["A", "B", "C", "D", "E", "J", "K"]
            for number in range(1, 4)
        ]


        self.flattened_list_train = []

        for filename in filenames:

            file_path = self.train_path / filename

            with open(file_path, "r") as file:

                self.flattened_list_train.append(
                    [
                        line.strip()
                        for line in file.readlines()
                    ]
                )


        self.flattened_list_test = []

        for filename in filenames:

            file_path = self.test_path / filename

            with open(file_path, "r") as file:

                self.flattened_list_test.append(
                    [
                        line.strip()
                        for line in file.readlines()
                    ]
                )

    def convert_data_function(self):

        self.train_inputs = []
        self.test_inputs = []


        # -------------------------
        # Convert training data
        # -------------------------
        for raw_data in self.flattened_list_train:

            converted_list = []

            for line in raw_data:

                converted_list.extend(
                    [
                        1 if char == "#" else -1
                        for char in line
                    ]
                )


            # Add bias neuron
            converted_list.append(1)

            self.train_inputs.append(converted_list)



        # -------------------------
        # Convert test data
        # -------------------------
        for raw_data in self.flattened_list_test:

            converted_list = []

            for line in raw_data:

                converted_list.extend(
                    [
                        1 if char != "." else -1
                        for char in line
                    ]
                )


            # Add bias neuron
            converted_list.append(1)

            self.test_inputs.append(converted_list)

    def train_and_test_model(self):

        self.current_epoch = 0


        for epoch in range(self.epoch_number):


            # -------------------------
            # Training phase
            # -------------------------
            for data_index in range(len(self.train_inputs)):


                for neuron_index in range(self.number_of_output_neurons):


                    y_in = np.dot(
                        np.array(self.train_inputs[data_index]),
                        self.weights[neuron_index]
                    )


                    # Target output
                    if math.floor(data_index / 3) == neuron_index:

                        target = 1

                    else:

                        target = -1



                    # Activation function
                    if y_in > self.threshold:

                        y = 1

                    elif y_in < -self.threshold:

                        y = -1

                    else:

                        y = 0



                    # Weight update
                    if target != y:


                        delta = target * self.learning_rate


                        delta_weights = [
                            element * delta
                            for element in self.train_inputs[data_index]
                        ]


                        self.weights[neuron_index] = [
                            self.weights[neuron_index][k] + delta_weights[k]
                            for k in range(len(delta_weights))
                        ]



            # -------------------------
            # Optional training accuracy
            # -------------------------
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



                prediction = [-1] * self.number_of_output_neurons
                prediction[np.argmax(outputs)] = 1



                if prediction != target:

                    mistakes += 1



            train_error = (
                mistakes / len(self.train_inputs)
            ) * 100



            print(
                f"epoch = {epoch + 1}, "
                f"training error = {train_error}%"
            )



            self.current_epoch = epoch + 1



        # =====================================================
        # Final testing phase (after training is complete)
        # =====================================================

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



        print("-" * 70)

        print(
            f"Final test error = {test_error}%"
        )

if __name__ == "__main__":
    model = Perceptron()