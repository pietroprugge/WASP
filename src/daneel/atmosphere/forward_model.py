from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import taurex           

from taurex.cache import OpacityCache, CIACache
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.temperature import Isothermal,Guillot2010
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.model import TransmissionModel,EmissionModel, DirectImageModel
from taurex.contributions import AbsorptionContribution, CIAContribution, RayleighContribution
from taurex.binning import FluxBinner

class model_atmosphere:

    def __init__(self, config: dict):
    
        """
        Initialize the forward model for atmosphere with parameters from configuration file.
        """
        taurex.log.disableLogging()
        clf_cfg = config["Atmosphere"]      
        self.XSEC_path = clf_cfg.get("path_XSEC")
        self.CIA_path = clf_cfg.get("path_CIA")
        self.OUT_SPECTRUM_path = Path(clf_cfg.get("path_OUT_SPECTRUM"))
        self.OUT_FIGURE_path = Path(clf_cfg.get("path_OUT_FIGURE"))
        self.name = clf_cfg.get("name_plot","planet X")
        self.plot_title = clf_cfg.get("plot_title")
        self.output_filename = clf_cfg.get("output_filename", f"spectrum_{self.name}.dat")
        self.figure_filename = clf_cfg.get("figure_filename", f"spectrum{self.name}.png")
        #model 
        self.type_model = clf_cfg.get("type_model", "TM")

        # Gas abundances
        self.H2O = float(clf_cfg.get("H2O", 1e-4))
        self.CH4 = float(clf_cfg.get("CH4", 1e-6))
        self.CO = float(clf_cfg.get("CO", 1e-6))
        self.K = float(clf_cfg.get("K", 1e-6))
        self.CO2 = float(clf_cfg.get("CO2", 1e-6))
        self.O2 = float(clf_cfg.get("O2", 1e-6))

        #different contribution 
        self.Rayleigh = clf_cfg.get("Rayleigh", True)
        self.absorption = clf_cfg.get("absorption", True)
        self.cia = clf_cfg.get("cia", True)

        #temperature profile 
        self.temp_prof = clf_cfg.get("TEMP_PROFILE", "guillot")

        # Planet & star parameters
        self.atm_t_irr = float(clf_cfg.get("T_IRR",1200.0))
        self.planet_mass_mj = float(clf_cfg.get("PLANET_MASS_MJ", 0.28))
        self.planet_radius_rj = float(clf_cfg.get("PLANET_RADIUS_RJ", 1.25))
        self.star_radius_rsun = float(clf_cfg.get("STAR_RADIUS_RSUN", 0.895))
        self.star_t_k = float(clf_cfg.get("STAR_T_K", 5460.0))
        self.atm_t_k = float(clf_cfg.get("ATM_T_K", 1116.0))

        # Atmospheric grid & composition
        self.n_layers = int(clf_cfg.get("N_LAYERS", 100))
        self.p_min_pa = float(clf_cfg.get("P_MIN_PA", 1e-4))
        self.p_max_pa = float(clf_cfg.get("P_MAX_PA", 1e6))
        self.he_h2_ratio = float(clf_cfg.get("HE_H2_RATIO", 0.17))

    def setup_opacities(self):

        XSECS = Path(self.XSEC_path)
        CIA = Path(self.CIA_path)
               
        OpacityCache().clear_cache()
        OpacityCache().set_opacity_path(str(XSECS))
        CIACache().set_cia_path(str(CIA))

    def building_planet(self):

        self.planet = Planet(planet_mass=self.planet_mass_mj, planet_radius=self.planet_radius_rj)

    def building_star(self):

        self.star = BlackbodyStar(temperature=self.star_t_k, radius=self.star_radius_rsun)

    def building_temperature_profile(self):

        if(self.temp_prof == "guillot"):
            self.temperature_profile = Guillot2010(T_irr = self.atm_t_irr)
        else:
            self.temperature_profile = Isothermal(T = self.atm_t_k)

    def building_chemistry(self):

        self.chemistry = TaurexChemistry(fill_gases=['H2','He'], ratio = self.he_h2_ratio)

        gases = {
            'H2O': self.H2O,
            'CH4': self.CH4,
            'CO':  self.CO,
            'K':   self.K,
            'CO2': self.CO2,
            'O2':  self.O2,
        }

        for mol, value in gases.items():
            self.chemistry.addGas(ConstantGas(mol, mix_ratio=float(value)))

    def building_model(self):

        if(self.type_model == "TM"):
            self.model_atm = TransmissionModel(
                planet=self.planet,
                star=self.star,
                temperature_profile=self.temperature_profile,
                chemistry=self.chemistry,
                nlayers=self.n_layers,
                atm_min_pressure=self.p_min_pa,
                atm_max_pressure=self.p_max_pa
            )
        elif(self.type_model == "EM"):
            self.model_atm = EmissionModel(
                planet=self.planet,
                star=self.star,
                temperature_profile=self.temperature_profile,
                chemistry=self.chemistry,
                nlayers=self.n_layers,
                atm_min_pressure=self.p_min_pa,
                atm_max_pressure=self.p_max_pa
            )
        elif(self.type_model == "DI"):
            self.model_atm = DirectImageModel(
                planet=self.planet,
                star=self.star,
                temperature_profile=self.temperature_profile,
                chemistry=self.chemistry,
                nlayers=self.n_layers,
                atm_min_pressure=self.p_min_pa,
                atm_max_pressure=self.p_max_pa)
            
    def adding_contribution(self):

        if(self.absorption == True): self.model_atm.add_contribution(AbsorptionContribution())
        if(self.cia == True): self.model_atm.add_contribution(CIAContribution(cia_pairs=['H2-H2', 'H2-He']))
        if(self.Rayleigh == True): self.model_atm.add_contribution(RayleighContribution())

    def plot_and_save(self):
        self.OUT_SPECTRUM_path.mkdir(parents=True, exist_ok=True)
        self.OUT_FIGURE_path.mkdir(parents=True, exist_ok=True)
        native_result = self.model_atm.model()     
        native_wn = np.asarray(native_result[0])  
        N_BINS = 1000
        TARGET_WN = np.sort(1e4 / np.logspace(-0.4, 1.1, N_BINS)) 
        binner = FluxBinner(wngrid=TARGET_WN)   
        bin_wn, bin_depth, _, _ = binner.bin_model(native_result) 

        wavelength_um = 1e4 / np.asarray(bin_wn, dtype=float)
        depth = np.asarray(bin_depth, dtype=float)
        order = np.argsort(wavelength_um)  
        wavelength_um = wavelength_um[order]
        depth = depth[order]
        uncertainty = np.full(depth.shape, 1e-5, dtype=float)  

        spectrum_path = self.OUT_SPECTRUM_path / self.output_filename
        figure_path = self.OUT_FIGURE_path / self.figure_filename

        # Configure labels, units, colors, and headers for each model type
        if self.type_model == "TM":
            y_plot = 100 * depth
            y_label = r'Transit depth $(R_p/R_\star)^2$ (%)'
            title = 'Synthetic Transmission Spectrum (TM)'
            color = 'navy'
            header = 'wavelength_um transit_depth_fraction uncertainty_fraction'
        elif self.type_model == "EM":
            y_plot = 1e6 * depth  # Convert to ppm for cleaner readability
            y_label = r'Eclipse depth $F_p/F_\star$ (ppm)'
            title = 'Synthetic Emission Spectrum (EM)'
            color = 'teal'
            header = 'wavelength_um eclipse_depth_fraction uncertainty_fraction'
        elif self.type_model == "DI":
            y_plot = depth
            y_label = r'Flux ($\mathrm{W\ m^{-2}\ \mu m^{-1}}$)'
            title = 'Synthetic Direct Imaging Spectrum (DI)'
            color = 'crimson'
            header = 'wavelength_um flux uncertainty'
        else:
            raise ValueError(f"Unknown type_model '{self.type_model}'. Use 'TM', 'EM', or 'DI'.")

        if self.plot_title:
            title = self.plot_title

        # Save data with the matching column header
        np.savetxt(
            spectrum_path,
            np.column_stack([wavelength_um, depth, uncertainty]),
            fmt='%.10e',
            header=header,
        )

        # Plot
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(
            wavelength_um,
            y_plot,
            color=color,
            lw=1.3,
            label=f'Flux-binned spectrum ({self.type_model})',
        )
        ax.set_xscale('log')
        ax.set_xlim(wavelength_um.min() * 0.95, wavelength_um.max() * 1.04)
        ax.set_xticks([0.6, 0.8, 1, 1.5, 2, 3, 4, 5, 7, 10])
        ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
        ax.set_xlabel(r'Wavelength $\lambda$ ($\mu$m)')
        ax.set_ylabel(y_label)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(figure_path, dpi=300, bbox_inches='tight')
        plt.show()


    def run(self):
        taurex.log.disableLogging()
        self.setup_opacities()
        self.building_planet()
        self.building_star()
        self.building_temperature_profile()
        self.building_chemistry()
        self.building_model()
        self.adding_contribution()
        self.model_atm.build()
        self.plot_and_save()