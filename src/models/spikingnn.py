"""
TODO: Add documentation here
"""

import os

import torchvision.datasets
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
from torch.autograd import Variable


class SpikingNeuronLayerRNN(nn.Module):

    def __init__(
        self,
        device,
        n_inputs=28 * 28,
        n_hidden=100,
        decay_multiplier=0.9,
        threshold=2.0,
        penalty_threshold=2.5,
    ):
        super(SpikingNeuronLayerRNN, self).__init__()
        self.device = device
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.decay_multiplier = decay_multiplier
        self.threshold = threshold
        self.penalty_threshold = penalty_threshold

        self.fc = nn.Linear(n_inputs, n_hidden)

        self.init_parameters()
        self.reset_state()
        self.to(self.device)

    def init_parameters(self):
        for param in self.parameters():
            if param.dim() >= 2:
                nn.init.xavier_uniform_(param)

    def reset_state(self):
        self.prev_inner = torch.zeros([self.n_hidden]).to(self.device)
        self.prev_outer = torch.zeros([self.n_hidden]).to(self.device)

    def forward(self, x):
        """
        Call the neuron at every time step.

        x: activated_neurons_below

        return: a tuple of (state, output) for each time step. Each item in the tuple
        are then themselves of shape (batch_size, n_hidden) and are PyTorch objects, such
        that the whole returned would be of shape (2, batch_size, n_hidden) if casted.
        """
        if self.prev_inner.dim() == 1:
            # Adding batch_size dimension directly after doing a `self.reset_state()`:
            batch_size = x.shape[0]
            self.prev_inner = torch.stack(batch_size * [self.prev_inner])
            self.prev_outer = torch.stack(batch_size * [self.prev_outer])

        # 1. Weight matrix multiplies the input x
        input_excitation = self.fc(x)

        # 2. We add the result to a decayed version of the information we already had.
        inner_excitation = input_excitation + self.prev_inner * self.decay_multiplier

        # 3. We compute the activation of the neuron to find its output value,
        #    but before the activation, there is also a negative bias that refrain thing from firing too much.
        outer_excitation = F.relu(inner_excitation - self.threshold)

        # 4. If the neuron fires, the activation of the neuron is subtracted to its inner state
        #    (and with an extra penalty for increase refractory time),
        #    because it discharges naturally so it shouldn't fire twice.
        do_penalize_gate = (outer_excitation > 0).float()
        # TODO: remove following /2?
        inner_excitation = (
            inner_excitation
            - (self.penalty_threshold / self.threshold * inner_excitation)
            * do_penalize_gate
        )

        # 5. The outer excitation has a negative part after the positive part.
        outer_excitation = outer_excitation  # + torch.abs(self.prev_outer) * self.decay_multiplier / 2.0

        # 6. Setting internal values before returning.
        #    And the returning value is the one of the previous time step to delay
        #    activation of 1 time step of "processing" time. For logits, we don't take activation.
        delayed_return_state = self.prev_inner
        delayed_return_output = self.prev_outer
        self.prev_inner = inner_excitation
        self.prev_outer = outer_excitation
        return delayed_return_state, delayed_return_output


class InputDataToSpikingPerceptronLayer(nn.Module):

    def __init__(self, device):
        super(InputDataToSpikingPerceptronLayer, self).__init__()
        self.device = device

        self.reset_state()
        self.to(self.device)

    def reset_state(self):
        #     self.prev_state = torch.zeros([self.n_hidden]).to(self.device)
        pass

    def forward(self, x, is_2D=True):
        x = x.view(x.size(0), -1)  # Flatten 2D image to 1D for FC
        random_activation_perceptron = torch.rand(x.shape).to(self.device)
        return random_activation_perceptron * x


class OutputDataToSpikingPerceptronLayer(nn.Module):

    def __init__(self, average_output=True):
        """
        average_output: might be needed if this is used within a regular neural net as a layer.
        Otherwise, sum may be numerically more stable for gradients with setting average_output=False.
        """
        super(OutputDataToSpikingPerceptronLayer, self).__init__()
        if average_output:
            self.reducer = lambda x, dim: x.sum(dim=dim)
        else:
            self.reducer = lambda x, dim: x.mean(dim=dim)

    def forward(self, x):
        if type(x) == list:
            x = torch.stack(x)
        return self.reducer(x, 0)


class SpikingNet(nn.Module):

    def __init__(
        self,
        device,
        n_time_steps,
        begin_eval,
        n_inputs=28 * 28,
        n_hidden=100,
        n_outputs=10,
        decay_multiplier=0.9,
        threshold=1.0,
        penalty_threshold=1.5,
    ):
        super(SpikingNet, self).__init__()
        assert 0 <= begin_eval and begin_eval < n_time_steps
        self.device = device
        self.n_time_steps = n_time_steps
        self.begin_eval = begin_eval

        self.input_conversion = InputDataToSpikingPerceptronLayer(device)

        self.layer1 = SpikingNeuronLayerRNN(
            device,
            n_inputs=n_inputs,
            n_hidden=n_hidden,
            decay_multiplier=decay_multiplier,
            threshold=threshold,
            penalty_threshold=penalty_threshold,
        )

        self.layer2 = SpikingNeuronLayerRNN(
            device,
            n_inputs=n_hidden,
            n_hidden=n_outputs,
            decay_multiplier=decay_multiplier,
            threshold=threshold,
            penalty_threshold=penalty_threshold,
        )

        self.output_conversion = OutputDataToSpikingPerceptronLayer(
            average_output=False
        )  # Sum on outputs.

        self.to(self.device)

    def forward_through_time(self, x):
        """
        This acts as a layer. Its input is non-time-related, and its output too.
        So the time iterations happens inside, and the returned layer is thus
        passed through global average pooling on the time axis before the return
        such as to be able to mix this pipeline with regular backprop layers such
        as the input data and the output data.
        """
        self.input_conversion.reset_state()
        self.layer1.reset_state()
        self.layer2.reset_state()

        out = []

        all_layer1_states = []
        all_layer1_outputs = []
        all_layer2_states = []
        all_layer2_outputs = []
        for _ in range(self.n_time_steps):
            xi = self.input_conversion(x)

            # For layer 1, we take the regular output.
            layer1_state, layer1_output = self.layer1(xi)

            # We take inner state of layer 2 because it's pre-activation and thus acts as out logits.
            layer2_state, layer2_output = self.layer2(layer1_output)

            all_layer1_states.append(layer1_state)
            all_layer1_outputs.append(layer1_output)
            all_layer2_states.append(layer2_state)
            all_layer2_outputs.append(layer2_output)
            out.append(layer2_state)

        out = self.output_conversion(out[self.begin_eval :])
        return out, [
            [all_layer1_states, all_layer1_outputs],
            [all_layer2_states, all_layer2_outputs],
        ]

    def forward(self, x):
        out, _ = self.forward_through_time(x)
        return F.log_softmax(out, dim=-1)

    def visualize_all_neurons(self, x):
        assert (
            x.shape[0] == 1 and len(x.shape) == 4
        ), "Pass only 1 example to SpikingNet.visualize(x) with outer dimension shape of 1."
        _, layers_state = self.forward_through_time(x)
        from src.visualize.plots import visualize_all_neurons

        visualize_all_neurons(layers_state)

    def visualize_neuron(self, x, layer_idx, neuron_idx):
        assert (
            x.shape[0] == 1 and len(x.shape) == 4
        ), "Pass only 1 example to SpikingNet.visualize(x) with outer dimension shape of 1."
        _, layers_state = self.forward_through_time(x)
        from src.visualize.plots import visualize_neuron

        visualize_neuron(layers_state, layer_idx, neuron_idx)


class NonSpikingNet(nn.Module):

    def __init__(self):
        super(NonSpikingNet, self).__init__()
        self.layer1 = nn.Linear(28 * 28, 100)
        self.layer2 = nn.Linear(100, 10)

    def forward(self, x, is_2D=True):
        x = x.view(x.size(0), -1)  # Flatten 2D image to 1D for FC
        x = F.relu(self.layer1(x))
        x = self.layer2(x)
        return F.log_softmax(x, dim=-1)


def build_spiking_net(config, device):
    model_cfg = config.get("model", {})
    layer_cfg = model_cfg.get("layer", {})

    n_time_steps = model_cfg.get("n_time_steps", 128)
    begin_eval = model_cfg.get("begin_eval", 0)
    n_inputs = layer_cfg.get("n_inputs", 28 * 28)
    n_hidden = layer_cfg.get("n_hidden", 100)
    decay_multiplier = layer_cfg.get("decay_multiplier", 0.9)
    threshold = layer_cfg.get("threshold", 1.0)
    penalty_threshold = layer_cfg.get("penalty_threshold", 1.5)

    return SpikingNet(
        device,
        n_time_steps=n_time_steps,
        begin_eval=begin_eval,
        n_inputs=n_inputs,
        n_hidden=n_hidden,
        n_outputs=10,
        decay_multiplier=decay_multiplier,
        threshold=threshold,
        penalty_threshold=penalty_threshold,
    )
