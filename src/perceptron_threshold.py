from pathlib import Path
import math
import numpy as np

class Perceptron():
    def __init__(self):

        self.number_of_input_neurons = 63
        self.number_of_output_neurons = 7

        self.epoch_number = 100
        self.learning_rate = 0.02
        self.perform_test_every_this_epoch = 1


        self.thresholds = np.linspace(
            0.2,
            10.2,
            num=50
        )

        PROJECT_ROOT = Path(__file__).resolve().parent.parent
        self.data_path = PROJECT_ROOT / "data"


        self.read_data_function()
        self.convert_data_function()


        self.best_error_rates = []


        # Test different thresholds on test data

        for threshold in self.thresholds:

            print(
                f"\nTesting threshold = {round(threshold,2)}"
            )

            self.threshold = threshold

            self.initialize_weights()


            best_error, best_epoch = self.train(
                validation="test"
            )


            self.best_error_rates.append(best_error)


            print(
                f"Best test error = {best_error}% "
                f"at epoch {best_epoch}"
            )


        print("*" * 70)


        # Test convergence on training data

        for threshold in self.thresholds:

            print(
                f"\nTraining convergence threshold = "
                f"{round(threshold,2)}"
            )


            self.threshold = threshold

            self.initialize_weights()


            self.train(
                validation="train"
            )

    def initialize_weights(self):

        self.weights = [
            np.zeros(self.number_of_input_neurons + 1)
            for _ in range(self.number_of_output_neurons)
        ]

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

    def train(self, validation="train"):

        best_error = 100
        best_epoch = 0


        for epoch in range(self.epoch_number):


            # -------------------
            # Training
            # -------------------

            for data_index, sample in enumerate(self.train_inputs):

                for neuron_index in range(
                    self.number_of_output_neurons
                ):


                    y_in = np.dot(
                        sample,
                        self.weights[neuron_index]
                    )


                    target = (
                        1
                        if math.floor(data_index / 3)
                        == neuron_index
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



            # -------------------
            # Evaluation
            # -------------------

            if validation == "test":

                error = self.evaluate(
                    self.test_inputs
                )

            else:

                error = self.evaluate(
                    self.train_inputs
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

            target[math.floor(i/3)] = 1



            outputs = []


            for neuron in range(
                self.number_of_output_neurons
            ):

                outputs.append(
                    np.dot(
                        sample,
                        self.weights[neuron]
                    )
                )



            prediction = [-1] * self.number_of_output_neurons

            prediction[np.argmax(outputs)] = 1



            if prediction != target:

                mistakes += 1



        return (
            mistakes /
            len(dataset)
        ) * 100

if __name__ == '__main__':
    model=Perceptron()