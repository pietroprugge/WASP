from pathlib import Path
import numpy as np
from taurex.data.spectrum.observed import ObservedSpectrum
from taurex.cache import OpacityCache, CIACache
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.temperature import Isothermal
from taurex.model import TransmissionModel
from taurex.contributions import (AbsorptionContribution,CIAContribution,RayleighContribution)
from taurex.optimizer.nestle import NestleOptimizer
from taurex.core.priors import Gaussian
from time import perf_counter
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]

XSECS_PATH = ROOT / "data/atmosphere/xsecs"
CIA_PATH = ROOT / "data/atmosphere/cia/hitran"

class AtmosphericRetrieval:

    def __init__(self, config: dict):
        atm_cfg = config["atmosphere"]
        self.spectrum_path = ROOT / atm_cfg["spectrum_path"]
        self.output_file = ROOT / atm_cfg["output_file"]

        self.planet_mass = atm_cfg["planet"]["mass"]
        self.planet_radius = atm_cfg["planet"]["radius"]
        self.star_radius = atm_cfg["star"]["radius"]
        self.star_temperature = atm_cfg["star"]["temperature"]
        self.temperature = atm_cfg["temperature"]
        self.n_layers = atm_cfg["n_layers"]
        self.p_min = atm_cfg["p_min"]
        self.p_max = atm_cfg["p_max"]
        self.he_h2_ratio = atm_cfg["he_h2_ratio"]
        self.molecules = atm_cfg["molecules"]

        self.num_live_points = atm_cfg["optimizer"]["num_live_points"]
        self.tol = atm_cfg["optimizer"]["tol"]
        self.fitting = atm_cfg["fitting"]

    def load_spectrum(self):
        if not self.spectrum_path.is_file():
            raise FileNotFoundError(f"File not found: {self.spectrum_path}")
        
        self.obs = ObservedSpectrum(str(self.spectrum_path))
        print("Observed spectrum:", self.spectrum_path)
        print("Number of points:", len(self.obs.spectrum))
        print("Wavelength range:",self.obs.wavelengthGrid.min(),self.obs.wavelengthGrid.max(), "µm")
        print("Median uncertainty:",np.median(self.obs.errorBar) * 1e6, "ppm")

    def setup_opacities(self):
        OpacityCache().clear_cache()
        OpacityCache().set_opacity_path(str(XSECS_PATH))
        CIACache().set_cia_path(str(CIA_PATH))

        required = set(self.molecules)
        available = set(OpacityCache().find_list_of_molecules())
        missing = required - available
        if missing:
            raise ValueError(f"Missing molecular opacities: {sorted(missing)}")
        
    def setup_chemistry(self):
        self.chemistry = TaurexChemistry(fill_gases=['H2', 'He'],ratio=self.he_h2_ratio)

        for mol, value in self.molecules.items():
            self.chemistry.addGas(ConstantGas(mol, mix_ratio=float(10.0 ** value)))

    def setup_atmosphere(self):
        self.planet = Planet(planet_mass=self.planet_mass,planet_radius=self.planet_radius        )
        self.star = BlackbodyStar(temperature=self.star_temperature,radius=self.star_radius        )
        temperature = Isothermal(T=self.temperature)

        self.tm = TransmissionModel(
            planet=self.planet,
            star=self.star,
            temperature_profile=temperature,
            chemistry=self.chemistry,
            nlayers=self.n_layers,
            atm_min_pressure=self.p_min,
            atm_max_pressure=self.p_max,
        )
        self.tm.add_contribution(AbsorptionContribution())
        self.tm.add_contribution(CIAContribution(cia_pairs=['H2-H2', 'H2-He']))
        self.tm.add_contribution(RayleighContribution())
        self.tm.build()
        self.obin = self.obs.create_binner()
        print("Computing initial atmospheric model...", flush=True)
        self.tm.model(self.obs.wavenumberGrid)
        print("Atmospheric model successfully initialized.")
 
    def setup_optimizer(self):
        print("--- Setting up optimizer ---")
        self.opt = NestleOptimizer(num_live_points=self.num_live_points,tol=self.tol)
        self.opt.set_model(self.tm)
        self.opt.set_observed(self.obs)
#########unica differenza da notebook,prendo i cfg dallo yaml e divido così i parametri
        for name, cfg in self.fitting.items():        
            self.opt.enable_fit(name)
            self.opt.set_mode(name, cfg["mode"])

            if "bounds" in cfg:
                self.opt.set_boundary(name, cfg["bounds"]) #prior uniforme-lineare T e log di h2o
            if cfg.get("prior") == "gaussian":    #prior gauss per R planet
                self.opt.set_prior(name,Gaussian(mean=cfg["mean"],std=cfg["std"])) 

            print(f"Fitting parameter: {name}")
            print(f"Configuration: {cfg}")

        print(f"Number of live points: {self.num_live_points}")
        print(f"Tolerance: {self.tol}")
        print("Optimizer successfully configured.")

    def retrieve(self):
        print("\n--- Starting atmospheric retrieval ---")
        print(f"Number of live points: {self.num_live_points}")
        print("Starting nested sampling...", flush=True)

        t0 = perf_counter()
        self.opt.fit()
        elapsed = perf_counter() - t0

        print("Retrieval completed.")
        print(f"Execution time: {elapsed / 60:.2f} minutes")

    def get_results(self):
        print("\n--- Retrieval Results ---")
        sol, optimized_map, optimized_value, values = next(self.opt.get_solution())
        self.fit_params = dict(values)["fit_params"]

        for name in self.opt.fit_names:
            retrieved = self.fit_params[name]["value"]
            sigma_m = self.fit_params[name]["sigma_m"]
            sigma_p = self.fit_params[name]["sigma_p"]
            print(f"{name}: {retrieved:.6g} "f"(-{sigma_m:.6g}, +{sigma_p:.6g})")

        self.opt.update_model(optimized_map)
        self.retrieved_spectrum = self.obin.bin_model(self.tm.model(self.obs.wavenumberGrid))[1]

    def save_spectrum(self):
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        # Ordina le lunghezze d'onda in ordine crescente
        wlgrid = self.obs.wavelengthGrid
        model = self.retrieved_spectrum
        order = np.argsort(wlgrid)
        np.savetxt(self.output_file, np.column_stack((wlgrid[order], model[order])), header="Wavelength_um Transit_depth")
        print(f"Spectrum saved to: {self.output_file}")

    def run(self):
        print("\n=== Atmospheric Retrieval ===")
        self.load_spectrum()
        self.setup_opacities()
        self.setup_chemistry()
        self.setup_atmosphere()
        self.setup_optimizer()
        self.retrieve()
        self.get_results()
        self.save_spectrum()
        print("\n=== Atmospheric Retrieval completed ===")

    def show(self):
        from matplotlib.ticker import FormatStrFormatter

        self.load_spectrum()

        wavelength, retrieved_spectrum = np.loadtxt(
            self.output_file,
            unpack=True
        )

        obs_order = np.argsort(self.obs.wavelengthGrid)
        model_order = np.argsort(wavelength)

        obs_wl = self.obs.wavelengthGrid[obs_order]
        obs_depth = self.obs.spectrum[obs_order]
        obs_error = self.obs.errorBar[obs_order]

        model_wl = wavelength[model_order]
        model_depth = retrieved_spectrum[model_order]

        fig, ax = plt.subplots(figsize=(11, 5))

        ax.errorbar(
            obs_wl,
            100 * obs_depth,
            yerr=100 * obs_error,
            fmt='.',
            color='navy',
            ecolor='navy',
            markersize=4,
            elinewidth=0.9,
            alpha=0.8,
            label='Observed spectrum'
        )

        ax.plot(
            model_wl,
            100 * model_depth,
            color='crimson',
            lw=1.3,
            label='Retrieved model'
        )
        ax.set_xscale('log')

        ax.set_xticks(
            [0.6, 0.8, 1, 1.5, 2, 3, 4, 5, 6]
        )
        ax.xaxis.set_major_formatter(
            FormatStrFormatter('%g')
        )

        ax.set_xlim(
            obs_wl.min() * 0.95,
            6
        )

        ax.tick_params(axis='x', labelsize=10)

        ax.set_xlabel(r'Wavelength $\lambda$ ($\mu$m)')
        ax.set_ylabel(r'Transit depth $(R_p/R_\star)^2$ (%)')

        ax.set_title(
            'WASP-39 b Observed Spectrum vs Retrieved Model'
        )

        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False)

        fig.tight_layout()
        plot_path = self.output_file.with_name(
            "retrieved_spectrum.png"
        )

        fig.savefig(
            plot_path,
            dpi=300,
            bbox_inches='tight'
        )

        print(f"Plot saved to: {plot_path}")
        plt.show()