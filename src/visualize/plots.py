import matplotlib.pyplot as plt
import torch


def plot_input_image(x, label):
    x_cpu = x.detach().cpu()
    if x_cpu.dim() == 4:
        image = x_cpu[0, 0].numpy()
    elif x_cpu.dim() == 3:
        image = x_cpu[0].numpy()
    else:
        image = x_cpu.numpy()

    plt.figure(figsize=(12, 12))
    plt.imshow(image, cmap="gray")
    plt.title(f"Input image x of label y={label}:")
    plt.axis("off")
    plt.show()


def _stack_layer_values(values):
    return torch.stack(values).detach().cpu().numpy().squeeze().transpose()


def plot_layer(layer_values, title):
    width = max(16, layer_values.shape[0] / 8)
    height = max(4, layer_values.shape[1] / 8)
    plt.figure(figsize=(width, height))
    plt.imshow(layer_values, interpolation="nearest", cmap=plt.cm.rainbow)
    plt.title(title)
    plt.colorbar()
    plt.xlabel("Time")
    plt.ylabel("Neurons of layer")
    plt.show()


def plot_neuron(neuron_through_time, title):
    width = max(16, len(neuron_through_time) / 8)
    height = 4
    plt.figure(figsize=(width, height))
    plt.title(title)
    plt.plot(neuron_through_time)
    plt.xlabel("Time")
    plt.ylabel("Neuron's activation")
    plt.show()


def visualize_all_neurons(layers_state):
    for i, (all_layer_states, all_layer_outputs) in enumerate(layers_state):
        layer_state = _stack_layer_values(all_layer_states)
        layer_output = _stack_layer_values(all_layer_outputs)

        plot_layer(
            layer_state, title=f"Inner state values of neurons for layer {i}"
        )
        plot_layer(
            layer_output,
            title=f"Output spikes (activation) values of neurons for layer {i}",
        )


def visualize_neuron(layers_state, layer_idx, neuron_idx):
    all_layer_states, all_layer_outputs = layers_state[layer_idx]
    layer_state = _stack_layer_values(all_layer_states)
    layer_output = _stack_layer_values(all_layer_outputs)

    plot_neuron(
        layer_state[neuron_idx],
        title=f"Inner state values neuron {neuron_idx} of layer {layer_idx}",
    )
    plot_neuron(
        layer_output[neuron_idx],
        title=f"Output spikes (activation) values of neuron {neuron_idx} of layer {layer_idx}",
    )
