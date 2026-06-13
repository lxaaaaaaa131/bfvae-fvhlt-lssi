import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_squared_error
from scipy.optimize import minimize


def prepare_multi_output_data(X, y):
    """
    Prepare multi-output data for dirty model.

    """
    n_tasks = y.shape[1]

    X_list = []
    y_list = []

    for task_idx in range(n_tasks):
        X_list.append(X.copy())
        y_list.append(y[:, task_idx].copy())

    return X_list, y_list


class DirtyModel:
    """
    Implementation of the Dirty Model for Multi-task Learning.

    """

    def __init__(self, lambda_s=1.0, lambda_b=1.0, max_iter=1000, tol=1e-4):
        """
        Initialize the Dirty Model.

        """
        self.lambda_s = lambda_s
        self.lambda_b = lambda_b
        self.max_iter = max_iter
        self.tol = tol
        self.B = None
        self.S = None

    def _objective(self, params, X, y, n_features, n_tasks):
        # Reshape parameters
        B = params[:n_features * n_tasks].reshape(n_features, n_tasks)
        S = params[n_features * n_tasks:].reshape(n_features, n_tasks)

        # Calculate loss term
        loss = 0
        for k in range(n_tasks):
            loss += np.mean((X[k] @ (B[:, k] + S[:, k]) - y[k]) ** 2) / 2

        # L1,1 norm for S
        s_reg = self.lambda_s * np.sum(np.abs(S))

        # L1,inf norm for B
        b_reg = self.lambda_b * np.sum([np.max(np.abs(B[i, :])) for i in range(n_features)])

        return loss + s_reg + b_reg

    def fit(self, X, y):
        """
        Fit the Dirty Model.

        """
        # Check if we have multi-output format (X is 2D and y is 2D)
        if not isinstance(X, list) and not isinstance(y, list):
            if len(X.shape) == 2 and len(y.shape) == 2:
                # Convert to the list format expected by the model
                X, y = prepare_multi_output_data(X, y)

        # Convert X and y to lists if they're not already
        if not isinstance(X, list):
            if len(X.shape) == 3:  # X is 3D array (tasks, samples, features)
                X = [X[i] for i in range(X.shape[0])]
            else:
                X = [X]

        if not isinstance(y, list):
            if len(y.shape) == 2:  # y is 2D array (tasks, samples)
                y = [y[i] for i in range(y.shape[0])]
            else:
                y = [y]

        # Make sure X and y have the same number of tasks
        assert len(X) == len(y), f"Number of X arrays ({len(X)}) must match number of y arrays ({len(y)})"

        n_tasks = len(X)
        n_features = X[0].shape[1]

        # Initialize parameters to zero
        initial_params = np.zeros(2 * n_features * n_tasks)

        # Minimize the objective function
        result = minimize(
            self._objective,
            initial_params,
            args=(X, y, n_features, n_tasks),
            method='L-BFGS-B',
            options={'maxiter': self.max_iter, 'gtol': self.tol}
        )

        # Reshape the result
        params = result.x
        self.B = params[:n_features * n_tasks].reshape(n_features, n_tasks)
        self.S = params[n_features * n_tasks:].reshape(n_features, n_tasks)

        return self

    def predict(self, X):
        """
        Make predictions using the fitted model.

        """
        if self.B is None or self.S is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        n_tasks = self.B.shape[1]

        # Handle different input formats
        if isinstance(X, list):
            # List of arrays for different tasks
            y_pred = []
            for k in range(min(len(X), n_tasks)):
                pred = X[k] @ (self.B[:, k] + self.S[:, k])
                y_pred.append(pred)
            return y_pred
        else:
            # Single array, return predictions for all tasks
            y_pred = np.zeros((X.shape[0], n_tasks))
            for k in range(n_tasks):
                y_pred[:, k] = X @ (self.B[:, k] + self.S[:, k])
            return y_pred

    def get_parameters(self):
        """
        Get the parameter matrices.

        """
        if self.B is None or self.S is None:
            raise ValueError("Model not fitted yet. Call fit() first.")

        combined = self.B + self.S
        return self.B, self.S, combined


def visualize_dirty_model_results(B, S, lambda_B, lambda_S, beta=None, gamma=None,
                                  combined=None, title_prefix="", save_dir="dirty_model",
                                  label=None, show_annotations=True):
    """
    Visualize the Dirty Model parameter matrices and save them to files.

    """
    if combined is None:
        combined = B + S

    # Create directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)

    # Create parameter string for filenames
    param_str = f"lambdaB_{lambda_B:.4f}_lambdaS_{lambda_S:.4f}"
    if beta is not None and gamma is not None:
        param_str += f"_beta_{beta:.4f}_gamma_{gamma:.4f}"

    # Create title parameter string (including label if provided)
    title_param_str = param_str
    if label is not None:
        title_param_str = f"{param_str} (Label: {label})"

    # Create and save visualizations
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))

    # Plot B matrix
    im0 = axes[0].imshow(B, cmap='coolwarm', aspect='auto')
    axes[0].set_title(f"{title_prefix}B Matrix (Shared Features)\n{title_param_str}")
    axes[0].set_xlabel("Task")
    axes[0].set_ylabel("Feature")

    # Add annotations if requested
    if show_annotations:
        for i in range(B.shape[0]):
            for j in range(B.shape[1]):
                text = axes[0].text(j, i, f"{B[i, j]:.2f}",
                                    ha="center", va="center", color="black")

    plt.colorbar(im0, ax=axes[0])

    # Plot S matrix
    im1 = axes[1].imshow(S, cmap='coolwarm', aspect='auto')
    axes[1].set_title(f"{title_prefix}S Matrix (Task-Specific Features)\n{title_param_str}")
    axes[1].set_xlabel("Task")
    axes[1].set_ylabel("Feature")

    # Add annotations if requested
    if show_annotations:
        for i in range(S.shape[0]):
            for j in range(S.shape[1]):
                text = axes[1].text(j, i, f"{S[i, j]:.2f}",
                                    ha="center", va="center", color="black")

    plt.colorbar(im1, ax=axes[1])

    # Plot combined matrix
    im2 = axes[2].imshow(combined, cmap='coolwarm', aspect='auto')
    axes[2].set_title(f"{title_prefix}Combined Matrix (B + S)\n{title_param_str}")
    axes[2].set_xlabel("Task")
    axes[2].set_ylabel("Feature")

    # Add annotations if requested
    if show_annotations:
        for i in range(combined.shape[0]):
            for j in range(combined.shape[1]):
                text = axes[2].text(j, i, f"{combined[i, j]:.2f}",
                                    ha="center", va="center", color="black")

    plt.colorbar(im2, ax=axes[2])

    plt.tight_layout()

    # Save the full figure
    full_fig_path = os.path.join(save_dir, f"All_Matrices_{param_str}.png")
    plt.savefig(full_fig_path, dpi=300, bbox_inches='tight')

    # Save individual matrices
    plt.figure(figsize=(10, 8))
    plt.imshow(B, cmap='coolwarm', aspect='auto')
    plt.colorbar()
    plt.title(f"{title_prefix}B Matrix (Shared Features)\n{title_param_str}")
    plt.xlabel("Task")
    plt.ylabel("Feature")

    # Add annotations if requested
    if show_annotations:
        for i in range(B.shape[0]):
            for j in range(B.shape[1]):
                plt.text(j, i, f"{B[i, j]:.2f}",
                         ha="center", va="center", color="black")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"B_{param_str}.png"), dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 8))
    plt.imshow(S, cmap='coolwarm', aspect='auto')
    plt.colorbar()
    plt.title(f"{title_prefix}S Matrix (Task-Specific Features)\n{title_param_str}")
    plt.xlabel("Task")
    plt.ylabel("Feature")

    # Add annotations if requested
    if show_annotations:
        for i in range(S.shape[0]):
            for j in range(S.shape[1]):
                plt.text(j, i, f"{S[i, j]:.2f}",
                         ha="center", va="center", color="black")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"S_{param_str}.png"), dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 8))
    plt.imshow(combined, cmap='coolwarm', aspect='auto')
    plt.colorbar()
    plt.title(f"{title_prefix}Combined Matrix (B + S)\n{title_param_str}")
    plt.xlabel("Task")
    plt.ylabel("Feature")

    # Add annotations if requested
    if show_annotations:
        for i in range(combined.shape[0]):
            for j in range(combined.shape[1]):
                plt.text(j, i, f"{combined[i, j]:.2f}",
                         ha="center", va="center", color="black")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"Combined_{param_str}.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # Also save the matrices as numpy arrays
    np.save(os.path.join(save_dir, f"B_{param_str}.npy"), B)
    np.save(os.path.join(save_dir, f"S_{param_str}.npy"), S)
    np.save(os.path.join(save_dir, f"Combined_{param_str}.npy"), combined)

    print(f"Visualizations and matrices saved to {save_dir}/")
    return full_fig_path


def extract_latent_embeddings(model, data_loader, device):
    """
    Extract latent embeddings from a VAE model.

    """
    import torch

    all_latents = []
    all_inputs = []

    model.eval()
    with torch.no_grad():
        for batch in data_loader:
            x = batch['data'].to(device)

            # Forward pass to get latent representations
            encoded_output = model.encoder(x)
            mu = model.fc_mu(encoded_output)

            all_inputs.append(x.cpu().numpy())
            all_latents.append(mu.cpu().numpy())

    # Concatenate all batches
    all_inputs = np.vstack(all_inputs)
    all_latents = np.vstack(all_latents)

    return all_inputs, all_latents