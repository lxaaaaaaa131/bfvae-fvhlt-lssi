import torch
import torch.nn as nn


class MLP_bf_VAE(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dims=None, dropout_rate=0.2):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        encoder_layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.append(
                nn.Sequential(
                    nn.Linear(in_dim, h_dim),
                    nn.ReLU(),
                    nn.Dropout(p=dropout_rate),
                )
            )
            in_dim = h_dim

        self.encoder = nn.Sequential(*encoder_layers)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1], latent_dim)

        decoder_hidden_dims = list(hidden_dims)
        decoder_hidden_dims.reverse()

        decoder_layers = []
        in_dim = latent_dim
        for h_dim in decoder_hidden_dims:
            decoder_layers.append(
                nn.Sequential(
                    nn.Linear(in_dim, h_dim),
                    nn.ReLU(),
                    nn.Dropout(p=dropout_rate),
                )
            )
            in_dim = h_dim

        self.decoder = nn.Sequential(*decoder_layers)
        self.final_layer = nn.Linear(decoder_hidden_dims[-1], input_dim)

    def reparametrize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_var(h)

    def decode(self, z):
        h = self.decoder(z)
        return self.final_layer(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparametrize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar, z
