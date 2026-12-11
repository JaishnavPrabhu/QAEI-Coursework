import sys
from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import pandas as pd
import json
from unittest.mock import patch

fuel_flow_data = np.array([0.099, 0.279, 0.839, 1.023])

def cruise_mission(origin, destination, mach):

    lat1, lon1 = np.radians(origin)
    lat2, lon2 = np.radians(destination)

    R_earth = 6371.0

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (np.sin(delta_lat / 2)**2
         + np.cos(lat1) * np.cos(lat2)
         * np.sin(delta_lon / 2)**2)
    
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    distance = R_earth * c
    
    gamma = 1.4
    R_air = 287.05
    T = 216.66 

    speed_of_sound = np.sqrt(gamma * R_air * T)
    cruise_speed = mach * speed_of_sound 
    flight_time = (distance * 1000) / cruise_speed / 3600

    return distance, flight_time

def cruise_fuel(L_over_D, distance, mass_initial):

    g = 9.81           
    LHV = 43.2e6      
    eta_overall = 0.30

    C = g / (L_over_D * LHV * eta_overall)
    fuel_burn = mass_initial * (1 - np.exp(-C * distance * 1000))

    return fuel_burn

def NOx_EI(ei_vec, M, T, p, ff):

    T_SL = 288.15       # K
    p_SL = 101325       # Pa

    theta_amb = T / T_SL
    delta_amb = p / p_SL

    ff_SL = ff * (theta_amb**3.8 / delta_amb) * np.exp(0.2 * M**2)

    log_fuel_flow = np.log(fuel_flow_data)
    log_NOx_EI = np.log(ei_vec)

    log_NOx_EI_SL = np.interp(
        np.log(ff_SL),
        log_fuel_flow,
        log_NOx_EI
    )

    EI_SL = np.exp(log_NOx_EI_SL)

    q = 0.0
    H = -19 * (q - 0.0063)

    EI_cruise = EI_SL * np.sqrt(
        delta_amb**1.02 / theta_amb**3.3
    ) * np.exp(H)

    return EI_cruise

def nvPM_EI(ei_mat, M, T, p, kwargs):

    T_SL = 288.15     
    p_SL = 101325   

    ff = kwargs["fuel_flow"]
    ff_data = kwargs["fuel_flow_data"]

    theta_amb = T / T_SL
    delta_amb = p / p_SL

    ff_SL = ff * (theta_amb**3.8 / delta_amb) * np.exp(0.2 * M**2)

    log_mass_EI = np.interp(
        np.log(ff_SL),
        np.log(ff_data),
        np.log(ei_mat[:, 0])
    )
    
    log_number_EI = np.interp(
        np.log(ff_SL),
        np.log(ff_data),
        np.log(ei_mat[:, 1])
    )

    mass_EI = np.exp(log_mass_EI)
    number_EI = np.exp(log_number_EI)

    return mass_EI, number_EI
    
def cruise_emissions(fuel_burn, flight_time, mach, T_cruise,
                     p_cruise, number_of_engines, flights_per_year):

    annual_fuel_burn = fuel_burn * flights_per_year

    CO2_EI = 3.16

    CO2_per_flight = fuel_burn * CO2_EI
    annual_CO2 = annual_fuel_burn * CO2_EI

    ff = fuel_burn / (flight_time * 3600 * number_of_engines)

    NOx_EI_data = np.array([5.74, 10.79, 22.01, 28.88])

    EI_NOx_cruise = NOx_EI(
        NOx_EI_data, mach, T_cruise, p_cruise, ff
    )

    NOx_per_flight = fuel_burn * EI_NOx_cruise / 1000
    annual_NOx = NOx_per_flight * flights_per_year

    nvPM_mass_data = np.array([2.7, 0.4, 31.4, 37.7])
    nvPM_number_data = np.array([
        3.25e14, 4.07e13, 4.01e14, 3.12e14
    ])

    ei_mat = np.column_stack((
        nvPM_mass_data,
        nvPM_number_data
    ))

    options = {
        "fuel_flow": ff,
        "fuel_flow_data": fuel_flow_data
    }

    EI_nvPM_mass, EI_nvPM_number = nvPM_EI(
        ei_mat, mach, T_cruise, p_cruise, options
    )

    nvPM_mass_per_flight = fuel_burn * EI_nvPM_mass / 1e6
    annual_nvPM_mass = nvPM_mass_per_flight * flights_per_year

    nvPM_number_per_flight = fuel_burn * EI_nvPM_number
    annual_nvPM_number = nvPM_number_per_flight * flights_per_year

    return {
        "annual_fuel_burn": annual_fuel_burn,
        "CO2_per_flight": CO2_per_flight,
        "annual_CO2": annual_CO2,
        "ff": ff,
        "EI_NOx_cruise": EI_NOx_cruise,
        "NOx_per_flight": NOx_per_flight,
        "annual_NOx": annual_NOx,
        "EI_nvPM_mass": EI_nvPM_mass,
        "EI_nvPM_number": EI_nvPM_number,
        "nvPM_mass_per_flight": nvPM_mass_per_flight,
        "annual_nvPM_mass": annual_nvPM_mass,
        "nvPM_number_per_flight": nvPM_number_per_flight,
        "annual_nvPM_number": annual_nvPM_number
    }

def calc_LTO(ei_vec, fuel_flow_vec):

    time_minutes = np.array([0.7, 2.2, 4.0, 26.0])
    
    LTO_fuel_burn = fuel_flow_vec * time_minutes * 60

    total_LTO_fuel = np.sum(LTO_fuel_burn)

    LTO_emissions = LTO_fuel_burn * ei_vec

    total_LTO_emissions = np.sum(LTO_emissions)

    return total_LTO_fuel, total_LTO_emissions

def calc_waypoints(start, end, N):

    lat1, lon1 = np.radians(start)
    lat2, lon2 = np.radians(end)

    p1 = np.array([
        np.cos(lat1) * np.cos(lon1),
        np.cos(lat1) * np.sin(lon1),
        np.sin(lat1)
    ])

    p2 = np.array([
        np.cos(lat2) * np.cos(lon2),
        np.cos(lat2) * np.sin(lon2),
        np.sin(lat2)
    ])

    angle = np.arccos(np.clip(np.dot(p1, p2), -1, 1))
    fractions = np.linspace(0, 1, N)

    points = (
        np.sin((1 - fractions) * angle)[:, None] * p1
        + np.sin(fractions * angle)[:, None] * p2
    ) / np.sin(angle)

    latitudes = np.degrees(np.arctan2(
        points[:, 2],
        np.sqrt(points[:, 0]**2 + points[:, 1]**2)
    ))

    longitudes = np.degrees(np.arctan2(
        points[:, 1], points[:, 0]
    ))

    return np.column_stack((latitudes, longitudes))

def calc_area(lat, lon):

    R = 6371000
    
    dlat = lat[1] - lat[0]
    dlon = lon[1] - lon[0]
    
    lat_south = np.radians(lat - dlat / 2)
    lat_north = np.radians(lat + dlat / 2)

    area_lat = R**2 * np.radians(dlon) * (
        np.sin(lat_north) - np.sin(lat_south)
    )

    area = np.repeat(area_lat[:, None], len(lon), axis=1)

    return area

def calc_burden(vv, air, mol_mass):

    mol_mass_air = 28.97

    species_mass = vv * air * (mol_mass / mol_mass_air)

    total_burden = np.sum(species_mass)

    return total_burden

def calc_column(nc_file, species):

    mol_mass_O3 = 0.048
    N_A = 6.02214076e23
    
    with np.load(nc_file) as data:

        ozone = data["mean_global_O3"].astype(np.float64)
        area = data["cs_area"]

    ozone_2d = np.sum(ozone, axis=0)

    ozone_moles = ozone_2d / mol_mass_O3

    ozone_molecules = ozone_moles * N_A

    column = ozone_molecules / (area * 1e4)

    return column
    
def calc_exposure(concentration, population):

    weighted_concentration = concentration * population

    total_weighted_concentration = np.sum(weighted_concentration)

    total_population = np.sum(population)

    mean_exposure = total_weighted_concentration / total_population

    return mean_exposure

def grid_mission(start, end, annual_fuel_burn):

    waypoints = calc_waypoints(start, end, 1001)

    midpoints = (waypoints[:-1] + waypoints[1:]) / 2

    fuel_per_segment = annual_fuel_burn / (len(waypoints) - 1)

    lat_edges = np.arange(-90, 91, 1)
    lon_edges = np.arange(-180, 181, 1)

    fuel_grid, _, _ = np.histogram2d(
        midpoints[:, 0],
        midpoints[:, 1],
        bins=[lat_edges, lon_edges],
        weights=np.full(len(midpoints), fuel_per_segment)
    )

    lat_centres = (lat_edges[:-1] + lat_edges[1:]) / 2
    lon_centres = (lon_edges[:-1] + lon_edges[1:]) / 2

    area_km2 = calc_area(lat_centres, lon_centres) / 1e6

    fuel_density = fuel_grid / area_km2

    return fuel_grid, fuel_density
    
def calc_annual_contrails(contrail_files, route_distance):

    all_ef = []
    annual_EF = 0.0

    for file in contrail_files:

        with np.load(file) as data:
            ef = data["ef"]
            distance = float(data["distance_in_km"])

        all_ef.append(ef)

        ef_scaled = ef / distance * route_distance

        annual_EF += 2 * np.sum(ef_scaled)

    all_ef = np.concatenate(all_ef)

    warming = np.mean(all_ef > 0) * 100
    cooling = np.mean(all_ef < 0) * 100
    zero = np.mean(all_ef == 0) * 100

    return annual_EF, warming, cooling, zero

def T3_contrails(contrail_files, route_distance):

    annual_contrail_EF, warming, cooling, zero = calc_annual_contrails(
        contrail_files,
        route_distance
    )

    ERF_RF_ratio = 0.42
    AGWP100_CO2 = 8.8e-14 
    earth_area = 5.1e14 
    seconds_per_year = 365.25 * 24 * 3600

    contrail_CO2e_kg = (
        annual_contrail_EF * ERF_RF_ratio
        / (AGWP100_CO2 * earth_area * seconds_per_year)
    )

    contrail_CO2e_tonnes = contrail_CO2e_kg / 1000

    return {
        "annual_contrail_EF": annual_contrail_EF,
        "warming": warming,
        "cooling": cooling,
        "zero": zero,
        "contrail_CO2e_tonnes": contrail_CO2e_tonnes
    }

ARCO_STORE = "gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
VARIABLE_MAP = {
    "temperature": "air_temperature",
    "specific_humidity": "specific_humidity",
    "u_component_of_wind": "eastward_wind",
    "v_component_of_wind": "northward_wind",
    "vertical_velocity": "lagrangian_tendency_of_air_pressure",
    "specific_cloud_ice_water_content": "specific_cloud_ice_water_content",
}
CONVERSION_FACTOR = 0.42 / (8.8e-14 * 5.1e14 * 365.25 * 24 * 3600) / 1000
KEYS = ["departure_time", "month", "annual_weight"]
RESULT_COLUMNS = KEYS + ["energy_forcing_J"]

def make_sample_schedule():
    """Original seed-42 selection of two days per month, 09:00 UTC."""
    rng = np.random.default_rng(42)
    rows = []
    for month in range(1, 13):
        first = pd.Timestamp(2019, month, 1)
        days = pd.date_range(first, periods=first.days_in_month, freq="D")
        for day in sorted(rng.choice(days.to_numpy(), size=2, replace=False)):
            rows.append({"departure_time": pd.Timestamp(day) + pd.Timedelta(hours=9),
                         "month": month, "annual_weight": len(days)})
    return pd.DataFrame(rows)


def validate_results(results, schedule, complete=False):
    """Reject duplicates, unexpected dates/weights and non-finite forcing."""
    if not set(RESULT_COLUMNS).issubset(results.columns):
        raise ValueError("Missing advanced result columns")
    if not results["departure_time"].is_unique:
        raise ValueError("Duplicate advanced flight dates")
    matched = results.merge(schedule, on=KEYS, how="left", indicator=True,
                            validate="one_to_one")
    if not matched["_merge"].eq("both").all():
        raise ValueError("Cached results do not match the original sampling schedule")
    if not np.isfinite(results["energy_forcing_J"].to_numpy(dtype=float)).all():
        raise ValueError("Invalid cached energy forcing")
    if complete and (len(results) != len(schedule) or results["annual_weight"].sum() != 730):
        raise ValueError("Incomplete annual advanced results")


def summarize_advanced_contrails(results):
    """Same output keys as the basic T3_contrails, plus sampling uncertainty."""
    validate_results(results, make_sample_schedule(), complete=True)
    ef = results["energy_forcing_J"].to_numpy(dtype=float)
    w = results["annual_weight"].to_numpy(dtype=float)
    annual = float(np.dot(ef, w))
    variance = 0.0
    for month, group in results.groupby("month"):
        D = pd.Timestamp(2019, int(month), 1).days_in_month
        n = len(group)
        variance += (2 * D)**2 * (1 - n / D) * group["energy_forcing_J"].var(ddof=1) / n
    se = float(np.sqrt(variance))
    co2e = annual * CONVERSION_FACTOR
    co2e_se = se * CONVERSION_FACTOR
    return {
        "annual_contrail_EF": annual,
        "warming": float(w[ef > 0].sum() / w.sum() * 100),
        "cooling": float(w[ef < 0].sum() / w.sum() * 100),
        "zero": float(w[ef == 0].sum() / w.sum() * 100),
        "contrail_CO2e_tonnes": co2e,
        "sampled_flights": len(results),
        "annual_flights": int(w.sum()),
        "EF_SE": se,
        "CO2e_SE": co2e_se,
        "CO2e_CI_lower": co2e - 1.96 * co2e_se,
        "CO2e_CI_upper": co2e + 1.96 * co2e_se,
    }


def prep_pycontrails_input(start, end, departure, flight_time, mach,
                           mass_initial, fuel_burn, ff, EI_nvPM_number,
                           calc_waypoints, number_of_engines=2):
    """Create the same cruise-only flight as in Tutorial3.ipynb."""
    from pycontrails import Flight
    N = int(np.ceil(flight_time * 60)) + 1
    waypoints = calc_waypoints(start, end, N)
    times = pd.date_range(start=pd.Timestamp(departure),
                          end=pd.Timestamp(departure) + pd.Timedelta(hours=flight_time),
                          periods=N)
    return Flight(data={
        "longitude": waypoints[:, 1], "latitude": waypoints[:, 0],
        "altitude": np.full(N, 12192.0), "time": times,
        "mach_number": np.full(N, mach),
        "aircraft_mass": np.linspace(mass_initial, mass_initial - fuel_burn, N),
        "fuel_flow": np.full(N, ff * number_of_engines),
        "engine_efficiency": np.full(N, 0.30),
        "nvpm_ei_n": np.full(N, EI_nvPM_number),
    }, attrs={"aircraft_type": "A21N", "wingspan": 35.80, "flight_id": "LHR-BOS"})


class ARCOData:
    """Lazy public ARCO access; connect only if cached weather is missing."""
    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.store = None
        self.direct_ds = None

    def connect(self):
        import xarray as xr
        from gcsfs.core import GCSFileSystem
        if self.store is not None:
            return
        fs = GCSFileSystem(token="anon", timeout=20)
        self.store = fs.get_mapper(ARCO_STORE)
        self.direct_ds = xr.open_zarr(self.store, consolidated=True, chunks=None)
        ref = self.cache_dir / "20190103" / "met_hour00.nc"
        if ref.exists():
            with xr.open_dataset(ref) as ds:
                self.lon = ds.longitude.values.copy()
                self.lat = ds.latitude.values.copy()
                self.level = ds.level.values.copy()
        else:
            self.lon = np.arange(-100, 30.25, 0.25)
            self.lat = np.arange(25, 75.25, 0.25)
            self.level = np.array([150, 175, 200, 225, 250, 300, 350, 400])
        self.direct_lon = self.lon.copy()
        if float(self.direct_ds.longitude.min()) >= 0:
            self.direct_lon = self.direct_lon % 360

    def load_hour(self, timestamp):
        import xarray as xr
        self.connect()
        variables = {}
        for direct_name, original_name in VARIABLE_MAP.items():
            da = self.direct_ds[direct_name].sel(
                longitude=self.direct_lon, latitude=self.lat, level=self.level,
                time=[timestamp.to_datetime64()]).load()
            variables[original_name] = da.assign_coords(longitude=self.lon)
        ds = xr.Dataset(variables)
        ds.attrs.update(provider="ECMWF", dataset="ERA5", product="reanalysis")
        return ds

    def load_radiation(self, departure, end_time):
        import dask
        from pycontrails.models.cocip import Cocip
        from pycontrails.datalib.ecmwf import arco_era5, ERA5ARCO
        self.connect()
        source = ERA5ARCO(time=(departure, end_time), variables=Cocip.rad_variables,
                          pressure_levels=-1, cachestore=None)
        with patch.object(arco_era5, "COMBINED_STORE", self.store):
            radiation = source.open_metdataset()
        region = radiation.data.sel(longitude=slice(-100, 30), latitude=slice(25, 75))
        with dask.config.set(scheduler="single-threaded"):
            return region.load()


def _save_netcdf(ds, file):
    temp = file.with_suffix(".tmp")
    ds.to_netcdf(temp)
    temp.replace(file)


def simulate_sampled_day(departure, weather, start, end, flight_time, mach,
                         mass_initial, fuel_burn, ff, EI_nvPM_number,
                         calc_waypoints, number_of_engines=2):
    import xarray as xr
    import dask
    from pycontrails import MetDataset
    from pycontrails.models.cocip import Cocip
    from pycontrails.models.humidity_scaling import ConstantHumidityScaling

    departure = pd.Timestamp(departure)
    end_time = (departure + pd.Timedelta(hours=flight_time + 10)).ceil("h")
    times = pd.date_range(departure, end_time, freq="h")
    day_cache = weather.cache_dir / departure.strftime("%Y%m%d")
    day_cache.mkdir(parents=True, exist_ok=True)
    met_files = []
    for i, timestamp in enumerate(times):
        file = day_cache / f"met_hour{i:02d}.nc"
        if not file.exists():
            print(f"Downloading meteorology {i+1}/{len(times)}", flush=True)
            ds = weather.load_hour(timestamp)
            _save_netcdf(ds, file)
            ds.close()
        met_files.append(file)
    rad_file = day_cache / "rad.nc"
    if not rad_file.exists():
        print("Downloading radiation data...", flush=True)
        radiation = weather.load_radiation(departure, end_time)
        _save_netcdf(radiation, rad_file)
        radiation.close()
    with xr.open_mfdataset(met_files, combine="by_coords", parallel=False) as ds:
        with dask.config.set(scheduler="single-threaded"):
            met_day = ds.load()
    rad_day = xr.load_dataset(rad_file)
    for ds in (met_day, rad_day):
        if not np.array_equal(ds.time.values, times.to_numpy()):
            raise ValueError(f"Incorrect weather timestamps for {departure}")
    flight = prep_pycontrails_input(start, end, departure, flight_time, mach,
                                  mass_initial, fuel_burn, ff, EI_nvPM_number,
                                  calc_waypoints, number_of_engines)
    params = {"process_emissions": False, "verbose_outputs": True,
              "humidity_scaling": ConstantHumidityScaling(rhi_adj=0.98),
              "max_age": pd.Timedelta(hours=10)}
    model = Cocip(met=MetDataset(met_day), rad=MetDataset(rad_day), params=params)
    result = model.eval(source=flight)
    ef = result["ef"]
    if not np.all(np.isfinite(ef)):
        raise ValueError(f"Non-finite CoCiP energy forcing for {departure}")
    return float(np.sum(ef))


def T3_contrails_advanced(cache_dir, start, end, flight_time, mach,
                          mass_initial, fuel_burn, ff, EI_nvPM_number,
                          calc_waypoints, number_of_engines=2,
                          reuse_notebook_results=False):
    """Run/resume the 24-flight sample and calculate annual metrics.

    reuse_notebook_results=True permits reuse of the original notebook CSV,
    which has no configuration metadata. Only enable for the original BAU run.
    Otherwise a separate reproducible results CSV is generated/resumed.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    schedule = make_sample_schedule()
    # Weather cache was designed for this fixed route and departure window.
    if not (np.allclose(start, (51.4775, -0.4613888888888889), rtol=0, atol=1e-9)
            and np.allclose(end, (42.363055555555555, -71.00638888888889), rtol=0, atol=1e-9)
            and abs(flight_time - 6.323676087773419) < 1e-6):
        raise ValueError("This weather cache is configured for the original LHR-BOS trajectory")
    if reuse_notebook_results:
        expected = [0.78, 81183.24469742298, 14603.24469742298,
                    0.32073566103727813, 244488438096025.94, 2]
        actual = [mach, mass_initial, fuel_burn, ff, EI_nvPM_number, number_of_engines]
        if not np.allclose(actual, expected, rtol=1e-9, atol=0):
            raise ValueError("Original notebook results can only be reused for the original BAU inputs")
        file = cache_dir / "annual_contrail_results.csv"
    else:
        file = cache_dir / "annual_contrail_recomputed.csv"
        # Keep recomputed results tied to their aircraft/model inputs.
        config = {"start": list(start), "end": list(end), "flight_time": float(flight_time),
                  "mach": float(mach), "mass_initial": float(mass_initial),
                  "fuel_burn": float(fuel_burn), "ff": float(ff),
                  "EI_nvPM_number": float(EI_nvPM_number), "engines": int(number_of_engines),
                  "model": "CoCiP", "pycontrails_version_expected": "0.66.0",
                  "altitude_m": 12192.0, "humidity_adjustment": 0.98,
                  "max_age_hours": 10, "sample_seed": 42}
        config_file = cache_dir / "annual_contrail_recomputed_config.json"
        if file.exists() and not config_file.exists():
            raise ValueError("Recomputed results are missing their configuration file")
        if config_file.exists() and json.loads(config_file.read_text()) != config:
            raise ValueError("Recomputed results have a different configuration; use a separate cache")
        if not config_file.exists():
            config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")
    if file.exists():
        results = pd.read_csv(file, parse_dates=["departure_time"])
        validate_results(results, schedule)
        print(f"Using {len(results)} saved CoCiP flight results from {file}")
    else:
        results = pd.DataFrame(columns=RESULT_COLUMNS)
    weather = ARCOData(cache_dir)
    completed = set(results["departure_time"])
    for i, row in schedule.iterrows():
        departure = row["departure_time"]
        if departure in completed:
            continue
        print(f"Simulating flight {i+1}/24: {departure}", flush=True)
        ef = simulate_sampled_day(departure, weather, start, end, flight_time,
                                  mach, mass_initial, fuel_burn, ff, EI_nvPM_number,
                                  calc_waypoints, number_of_engines)
        new_row = pd.DataFrame([{**row.to_dict(), "energy_forcing_J": ef}])
        results = pd.concat([results, new_row], ignore_index=True) if len(results) else new_row
        temp = file.with_suffix(".tmp")
        results.to_csv(temp, index=False)
        temp.replace(file)
        print(f"Flight {i+1}/24 saved: {ef:.6e} J", flush=True)
    return summarize_advanced_contrails(results)


def pm25_to_morts(delta_pm):

    population_30 = 5.3e9
    mortality_rate = 0.007

    beta = np.log(1.01)

    delta_morts = (
        population_30
        * mortality_rate
        * (np.exp(beta * delta_pm) - 1)
    )

    return delta_morts
    
def o3_to_morts(delta_o3):

    population_30 = 5.3e9

    mortality_rate = 490 / 1e6

    beta = np.log(1.14) / 10

    delta_morts = (
        population_30
        * mortality_rate
        * (np.exp(beta * delta_o3) - 1)
    )

    return delta_morts
    
def health_impact(delta_o3, delta_pm):

    o3_morts = o3_to_morts(delta_o3)

    pm_morts = pm25_to_morts(delta_pm)

    return o3_morts, pm_morts
    
def aggregate_co2e(annual_co2, annual_nox, contrail_co2e):

    NOx_GWP100 = 34.7

    co2_tonnes = annual_co2 / 1000
    nox_co2e_tonnes = annual_nox * NOx_GWP100 / 1000

    contrail_co2e_tonnes = contrail_co2e

    total_co2e = (
        co2_tonnes
        + nox_co2e_tonnes
        + contrail_co2e_tonnes
    )

    return co2_tonnes, nox_co2e_tonnes, contrail_co2e_tonnes, total_co2e
    
def calc_us_vsl(year):

    VSL_2006 = 7.4e6
    epsilon = 0.7

    GDP_per_capita = {
        2006: 54993.5,
        2024: 68788.5
    }

    GDP_deflator = {
        2006: 84.071,
        2024: 125.587
    }

    G_y = GDP_per_capita[year]
    G_2006 = GDP_per_capita[2006]

    D_y = GDP_deflator[year]
    D_2006 = GDP_deflator[2006]

    VSL = (
        VSL_2006
        * (G_y / G_2006)**epsilon
        * (D_y / D_2006)
    )

    return VSL
    
def deaths_to_usd(deaths, vsl):

    cost = deaths * vsl

    return cost


def co2e_to_usd(co2e_tonnes, scc=226):

    cost = co2e_tonnes * scc

    return cost
    
def monetize_impacts(o3_morts, pm_morts, co2, nox, contrails, vsl):

    o3_cost = deaths_to_usd(o3_morts, vsl)
    pm_cost = deaths_to_usd(pm_morts, vsl)

    total_health_cost = o3_cost + pm_cost

    co2_cost = co2e_to_usd(co2)
    nox_cost = co2e_to_usd(nox)
    contrail_cost = co2e_to_usd(contrails)

    total_climate_cost = co2_cost + nox_cost + contrail_cost

    total_cost = total_health_cost + total_climate_cost

    return {
        "o3_cost": o3_cost,
        "pm_cost": pm_cost,
        "co2_cost": co2_cost,
        "nox_cost": nox_cost,
        "contrail_cost": contrail_cost,
        "health_cost": total_health_cost,
        "climate_cost": total_climate_cost,
        "total_cost": total_cost
    }
def run_ctm(base_file, atlantic_file):

    with np.load(base_file) as base:
        base_data = {
            "mean_global_O3": base["mean_global_O3"],
            "mean_global_air_mass": base["mean_global_air_mass"],
            "mean_sfc_O3": base["mean_sfc_O3"],
            "mean_sfc_PM": base["mean_sfc_PM"]
        }

    with np.load(atlantic_file) as atlantic:
        atlantic_data = {
            "mean_global_O3": atlantic["mean_global_O3"],
            "mean_global_air_mass": atlantic["mean_global_air_mass"],
            "mean_sfc_O3": atlantic["mean_sfc_O3"],
            "mean_sfc_PM": atlantic["mean_sfc_PM"]
        }

    return base_data, atlantic_data
    
def process_atmos(base_data, atlantic_data, base_file,
                  atlantic_file, population, f):

    mol_mass_air = 28.97
    mol_mass_O3 = 48.0

    ozone_base = base_data["mean_global_O3"].astype(np.float64)
    air_base = base_data["mean_global_air_mass"].astype(np.float64)

    ozone_atlantic = atlantic_data["mean_global_O3"].astype(np.float64)
    air_atlantic = atlantic_data["mean_global_air_mass"].astype(np.float64)

    vv_base = (ozone_base / air_base) * (mol_mass_air / mol_mass_O3)
    vv_atlantic = (
        (ozone_atlantic / air_atlantic)
        * (mol_mass_air / mol_mass_O3)
    )

    burden_base = calc_burden(vv_base, air_base, mol_mass_O3)
    burden_atlantic = calc_burden(
        vv_atlantic, air_atlantic, mol_mass_O3
    )

    delta_burden = burden_atlantic - burden_base
    delta_burden_scaled = delta_burden * f

    column_base = calc_column(base_file, "O3")
    column_atlantic = calc_column(atlantic_file, "O3")

    delta_column = column_atlantic - column_base
    delta_column_scaled = delta_column * f

    molecules_per_DU = 2.687e16
    delta_column_DU = delta_column_scaled / molecules_per_DU

    O3_base = base_data["mean_sfc_O3"]
    PM_base = base_data["mean_sfc_PM"]

    O3_atlantic = atlantic_data["mean_sfc_O3"]
    PM_atlantic = atlantic_data["mean_sfc_PM"]

    delta_O3 = (O3_atlantic - O3_base) * f * 1e9
    delta_PM = (PM_atlantic - PM_base) * f

    O3_exposure = calc_exposure(delta_O3, population)
    PM_exposure = calc_exposure(delta_PM, population)

    return {
        "delta_burden": delta_burden,
        "delta_burden_scaled": delta_burden_scaled,
        "delta_column_DU": delta_column_DU,
        "delta_O3": delta_O3,
        "delta_PM": delta_PM,
        "O3_exposure": O3_exposure,
        "PM_exposure": PM_exposure
    }

def main(data_dir, advanced=False):

    data_dir = Path(data_dir)

    emissions_file = data_dir / "Emissions" / "ATLANTIC.nc"

    atlantic_file = data_dir / "GC_Output" / "atlantic_data_v2.npz"
    base_file = data_dir / "GC_Output" / "base_data_v2.npz"

    aircraft = "Airbus A321neo"
    engine = "PW1100G"
    number_of_engines = 2

    LHR = (51.4775, -0.4613888888888889)
    BOS = (42.363055555555555, -71.00638888888889)

    mach = 0.78
    L_over_D = 20
    load_factor = 0.80
    flights_per_year = 730

    distance, flight_time = cruise_mission(LHR, BOS, mach)
    waypoints = calc_waypoints(LHR, BOS, 100)

    print(f"Number of waypoints: {len(waypoints)}")
    print(f"First waypoint: {waypoints[0]}")
    print(f"Last waypoint: {waypoints[-1]}")
    print(f"Cruise distance: {distance:.2f} km")
    print(f"Flight time: {flight_time:.2f} hours")
    
    MTOM = 97000
    fuel_capacity = 26300
    seats = 206
    passenger_mass = 100 

    max_payload = seats * passenger_mass
    OEW = MTOM - max_payload - fuel_capacity

    payload_mass = seats * load_factor * passenger_mass

    mass_final = OEW + payload_mass

    g = 9.81
    LHV = 43.2e6
    eta_overall = 0.30

    C = g / (L_over_D * LHV * eta_overall)

    mass_initial = mass_final * np.exp(C * distance * 1000)

    fuel_burn = cruise_fuel(L_over_D, distance, mass_initial)

    print(f"Cruise fuel burn per flight: {fuel_burn:.2f} kg")
    
    T_cruise = 216.65  # K
    p_cruise = 18780   # Pa

    emission_results = cruise_emissions(
        fuel_burn,
        flight_time,
        mach,
        T_cruise,
        p_cruise,
        number_of_engines,
        flights_per_year
    )

    annual_fuel_burn = emission_results["annual_fuel_burn"]

    CO2_per_flight = emission_results["CO2_per_flight"]
    annual_CO2 = emission_results["annual_CO2"]

    ff = emission_results["ff"]

    EI_NOx_cruise = emission_results["EI_NOx_cruise"]
    NOx_per_flight = emission_results["NOx_per_flight"]
    annual_NOx = emission_results["annual_NOx"]

    EI_nvPM_mass = emission_results["EI_nvPM_mass"]
    EI_nvPM_number = emission_results["EI_nvPM_number"]

    nvPM_mass_per_flight = emission_results["nvPM_mass_per_flight"]
    annual_nvPM_mass = emission_results["annual_nvPM_mass"]

    nvPM_number_per_flight = emission_results["nvPM_number_per_flight"]
    annual_nvPM_number = emission_results["annual_nvPM_number"]

    print(f"Annual fuel burn: {annual_fuel_burn:.2f} kg")
    print(f"CO2 emissions per flight: {CO2_per_flight:.2f} kg")
    print(f"Annual CO2 emissions: {annual_CO2:.2f} kg")
    print(f"Fuel flow per engine: {ff:.4f} kg/s")
    print(f"Cruise NOx EI: {EI_NOx_cruise:.2f} g/kg")
    print(f"NOx emissions per flight: {NOx_per_flight:.2f} kg")
    print(f"Annual NOx emissions: {annual_NOx:.2f} kg")
    print(f"Cruise nvPM mass EI: {EI_nvPM_mass:.2f} mg/kg")
    print(f"Cruise nvPM number EI: {EI_nvPM_number:.3e} particles/kg")
    print(f"nvPM mass per flight: {nvPM_mass_per_flight:.4f} kg")
    print(f"Annual nvPM mass: {annual_nvPM_mass:.2f} kg")
    print(f"nvPM number per flight: {nvPM_number_per_flight:.3e}")
    print(f"Annual nvPM number: {annual_nvPM_number:.3e}")

    fuel_grid, fuel_density = grid_mission(
        LHR, BOS, annual_fuel_burn
    )

    print(f"Gridded annual fuel burn: {np.sum(fuel_grid):.2f} kg")
    print(f"Fuel grid dimensions: {fuel_grid.shape}")

    results_dir = Path("Results_Advanced" if advanced else "Results_Basic")
    results_dir.mkdir(exist_ok=True)

    lat_edges = np.arange(-90, 91, 1)
    lon_edges = np.arange(-180, 181, 1)

    fuel_plot = np.ma.masked_where(fuel_density == 0, fuel_density)

    fig, ax = plt.subplots(
        figsize=(14, 7),
        subplot_kw={"projection": ccrs.PlateCarree()}
    )

    ax.set_global()
    ax.coastlines()

    im = ax.pcolormesh(
        lon_edges,
        lat_edges,
        fuel_plot,
        transform=ccrs.PlateCarree(),
        cmap="inferno",
        shading="auto"
    )

    cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.08)
    cb.set_label("Annual fuel burn (kg/km²)")

    ax.set_title("Annual Fuel Burn: LHR–BOS (730 Flights)")

    fig.savefig(results_dir / "Fuelburn.png", dpi=200, bbox_inches="tight")

    ax.set_extent(
        [-83, 5, 38, 60],
        crs=ccrs.PlateCarree()
    )

    im.set_cmap("viridis")

    ax.plot(LHR[1], LHR[0], "ro", markersize=5,
            transform=ccrs.PlateCarree())

    ax.plot(BOS[1], BOS[0], "ro", markersize=5,
            transform=ccrs.PlateCarree())

    ax.text(LHR[1] + 1, LHR[0] + 1, "LHR",
            fontsize=11, fontweight="bold",
            transform=ccrs.PlateCarree())

    ax.text(BOS[1] + 1, BOS[0] - 2, "BOS",
            fontsize=11, fontweight="bold",
            transform=ccrs.PlateCarree())

    ax.set_title("Annual Fuel Burn: LHR–BOS (North Atlantic)")

    ax.plot(
        waypoints[:, 1],
        waypoints[:, 0],
        color="red",
        linewidth=1.2,
        linestyle="--",
        alpha=0.85,
        transform=ccrs.PlateCarree(),
        zorder=5
    )

    fig.savefig(
        results_dir / "Fuelburn_NorthAtlantic.png",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Global and North Atlantic fuel-burn maps saved.")
    print("Fuelburn.png saved successfully.")

    with xr.open_dataset(emissions_file) as ds:

        lat = ds["lat"].values
        lon = ds["lon"].values

        area = calc_area(lat, lon)

        nox_2d = ds["nox"].isel(time=0).sum(dim="lev").values

    seconds_per_year = 365.25 * 24 * 3600

    total_nox = np.sum(nox_2d * area) * seconds_per_year

    f = annual_NOx / total_nox

    print(f"ATLANTIC annual NOx: {total_nox:.2f} kg")
    print(f"Scaling factor: {f:.8f}")
  
    population_file = data_dir / "GC_Output" / "Population_2015_c48.nc"

    with xr.open_dataset(population_file) as ds:
        population = ds["pop"].isel(time=0).values

    base_data, atlantic_data = run_ctm(
        base_file,
        atlantic_file
    )

    atmos_results = process_atmos(
        base_data,
        atlantic_data,
        base_file,
        atlantic_file,
        population,
        f
    )

    delta_burden = atmos_results["delta_burden"]
    delta_burden_scaled = atmos_results["delta_burden_scaled"]

    delta_column_DU = atmos_results["delta_column_DU"]

    delta_O3 = atmos_results["delta_O3"]
    delta_PM = atmos_results["delta_PM"]

    O3_exposure = atmos_results["O3_exposure"]
    PM_exposure = atmos_results["PM_exposure"]

    print(f"ATLANTIC ozone burden change: {delta_burden:.2f} kg")
    print(f"Scaled ozone burden change: {delta_burden_scaled:.2f} kg")
    print(f"Scaled ozone burden change: {delta_burden_scaled / 1e9:.6f} Tg")
    print(f"Minimum ozone column change: {np.min(delta_column_DU):.6e} DU")
    print(f"Maximum ozone column change: {np.max(delta_column_DU):.6e} DU")

    delta_O3_pptv = delta_O3 * 1000
    grid_file = data_dir / "GC_Output" / "c48_grid.nc4"

    with xr.open_dataset(grid_file) as grid:
        cs_lons = grid["lon"].values
        cs_lats = grid["lat"].values

    fig, ax = plt.subplots(
        figsize=(12, 6),
        subplot_kw={"projection": ccrs.PlateCarree()}
    )

    ax.set_global()

    max_change = np.nanmax(np.abs(delta_O3_pptv))

    for i in range(6):
        im = ax.pcolormesh(
            cs_lons[i],
            cs_lats[i],
            delta_O3_pptv[i],
            transform=ccrs.PlateCarree(),
            cmap="RdBu_r",
            vmin=-max_change,
            vmax=max_change,
            shading="auto"
        )

    ax.coastlines()

    cb = fig.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        pad=0.06,
        shrink=0.75
    )

    cb.set_label("Change in surface ozone (pptv)")

    ax.set_title(
        "Surface Ozone Change: LHR–BOS (730 Flights/Year)"
    )

    fig.savefig(
        results_dir / "Ozone.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Ozone.png saved successfully.")

    delta_PM_ng = delta_PM * 1000

    fig, ax = plt.subplots(
        figsize=(12, 6),
        subplot_kw={"projection": ccrs.PlateCarree()}
    )

    ax.set_global()

    max_change_PM = np.nanmax(np.abs(delta_PM_ng))

    for i in range(6):
        im = ax.pcolormesh(
            cs_lons[i],
            cs_lats[i],
            delta_PM_ng[i],
            transform=ccrs.PlateCarree(),
            cmap="RdBu_r",
            vmin=-max_change_PM,
            vmax=max_change_PM,
            shading="auto"
        )

    ax.coastlines()

    # Add colour bar
    cb = fig.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        pad=0.06,
        shrink=0.75
    )

    cb.set_label("Change in surface PM2.5 (ng/m³)")

    ax.set_title(
        "Surface PM2.5 Change: LHR–BOS (730 Flights/Year)"
    )

    fig.savefig(
        results_dir / "PM.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("PM.png saved successfully.")
    print(f"Population-weighted O3 change: {O3_exposure:.8f} ppbv")
    print(f"Population-weighted PM2.5 change: {PM_exposure:.8f} µg/m3")

    if advanced:
        contrail_results = T3_contrails_advanced(
            Path(__file__).resolve().parent / "ARCO_Cache" / "Direct_ARCO",
            LHR, BOS,
            flight_time, mach,
            mass_initial, fuel_burn,
            ff, EI_nvPM_number,
            calc_waypoints,
            number_of_engines=number_of_engines,
            reuse_notebook_results=True
        )
    else:
        contrail_dir = data_dir / "QAEI_Contrails"

        contrail_files = sorted(
            contrail_dir.glob("ATLANTIC_*.npz")
        )

        print(f"Contrail files found: {len(contrail_files)}")

        if len(contrail_files) != 12:
            raise FileNotFoundError(
                "Expected 12 ATLANTIC contrail files."
            )

        contrail_results = T3_contrails(
            contrail_files,
            distance
        )

    annual_contrail_EF = contrail_results["annual_contrail_EF"]
    warming = contrail_results["warming"]
    cooling = contrail_results["cooling"]
    zero = contrail_results["zero"]
    contrail_CO2e_tonnes = contrail_results["contrail_CO2e_tonnes"]

    print(f"Annual contrail EF: {annual_contrail_EF:.3e} J")
    print(f"Warming flights: {warming:.2f}%")
    print(f"Cooling flights: {cooling:.2f}%")
    print(f"Zero-forcing flights: {zero:.2f}%")

    print(
        f"Annual contrail climate impact: "
        f"{contrail_CO2e_tonnes:.2f} tonnes CO2e"
    )

    o3_morts, pm_morts = health_impact(
        O3_exposure,
        PM_exposure
    )

    total_morts = o3_morts + pm_morts

    print(f"Ozone mortalities: {o3_morts:.4f} deaths/year")
    print(f"PM2.5 mortalities: {pm_morts:.4f} deaths/year")
    print(f"Total mortalities: {total_morts:.4f} deaths/year")

    co2, nox, contrails, total_co2e = aggregate_co2e(
        annual_CO2,
        annual_NOx,
        contrail_CO2e_tonnes
    )

    print(f"CO2 impact: {co2:.2f} tonnes CO2e")
    print(f"NOx impact: {nox:.2f} tonnes CO2e")
    print(f"Contrail impact: {contrails:.2f} tonnes CO2e")
    print(f"Total climate impact: {total_co2e:.2f} tonnes CO2e")

    vsl = calc_us_vsl(2024)

    print(f"US VSL (2024): ${vsl:,.2f}")

    costs = monetize_impacts(
        o3_morts,
        pm_morts,
        co2,
        nox,
        contrails,
        vsl
    )

    print(f"Ozone cost: ${costs['o3_cost']:,.2f}")
    print(f"PM2.5 cost: ${costs['pm_cost']:,.2f}")
    print(f"CO2 cost: ${costs['co2_cost']:,.2f}")
    print(f"NOx cost: ${costs['nox_cost']:,.2f}")
    print(f"Contrail cost: ${costs['contrail_cost']:,.2f}")
    print(f"Total health cost: ${costs['health_cost']:,.2f}")
    print(f"Total climate cost: ${costs['climate_cost']:,.2f}")
    print(f"Total environmental cost: ${costs['total_cost']:,.2f}")

    annual_ASK = seats * distance * flights_per_year

    cost_per_ASK = costs["total_cost"] / annual_ASK

    climate_percentage = (
        costs["climate_cost"] / costs["total_cost"]
    ) * 100

    health_percentage = (
        costs["health_cost"] / costs["total_cost"]
    ) * 100

    print(f"Annual ASK: {annual_ASK:,.2f} seat-km")
    print(f"Environmental cost per ASK: ${cost_per_ASK:.4f}")
    print(f"Environmental cost per ASK: {cost_per_ASK * 100:.2f} US cents")
    print(f"Climate contribution: {climate_percentage:.2f}%")
    print(f"Health contribution: {health_percentage:.2f}%")

    numerical_file = results_dir / "numerical.dat"

    with open(numerical_file, "w", encoding="utf-8") as file:

        file.write("Legacy Airline: LHR-BOS, Airbus A321neo\n")
        method = "Advanced" if advanced else "Basic"
        file.write(f"{method} Environmental Impact Assessment\n\n")

        # Tutorial 1: Annual emissions
        file.write(f"Annual fuel burn (kg): {annual_fuel_burn:.2f}\n")
        file.write(f"Annual CO2 emissions (kg): {annual_CO2:.2f}\n")
        file.write(f"Annual NOx emissions (kg): {annual_NOx:.2f}\n")
        file.write(f"Annual nvPM mass (kg): {annual_nvPM_mass:.2f}\n")
        file.write(f"Annual nvPM number (particles): {annual_nvPM_number:.6e}\n\n")
        # Tutorial 2: Atmospheric impacts
        file.write(f"Global ozone burden change (Tg): {delta_burden_scaled / 1e9:.9f}\n")
        file.write(f"Ozone mortalities (deaths/year): {o3_morts:.6f}\n")
        file.write(f"PM2.5 mortalities (deaths/year): {pm_morts:.6f}\n\n")
        # Tutorial 3: Contrail impacts
        file.write(f"Net warming contrail flights (%): {warming:.2f}\n")
        file.write(f"Net cooling contrail flights (%): {cooling:.2f}\n")
        file.write(f"Contrail climate impact (tCO2e): {contrails:.2f}\n\n")
        # Tutorial 4: Climate impacts
        file.write(f"CO2 climate impact (tCO2e): {co2:.2f}\n")
        file.write(f"NOx climate impact (tCO2e): {nox:.2f}\n")
        file.write(f"Total climate impact (tCO2e): {total_co2e:.2f}\n\n")
        # Tutorial 4: Monetary impacts
        file.write(f"CO2 cost (USD): {costs['co2_cost']:.2f}\n")
        file.write(f"NOx cost (USD): {costs['nox_cost']:.2f}\n")
        file.write(f"Contrail cost (USD): {costs['contrail_cost']:.2f}\n")
        file.write(f"Ozone cost (USD): {costs['o3_cost']:.2f}\n")
        file.write(f"PM2.5 cost (USD): {costs['pm_cost']:.2f}\n")
        file.write(f"Total climate cost (USD): {costs['climate_cost']:.2f}\n")
        file.write(f"Total health cost (USD): {costs['health_cost']:.2f}\n")
        file.write(f"Total environmental cost (USD): {costs['total_cost']:.2f}\n")

        if advanced:
            file.write("\nAdvanced contrail diagnostics (stratified sampling)\n")
            file.write(f"Annual contrail energy forcing (J): {annual_contrail_EF:.6e}\n")
            file.write(f"Zero-forcing flights (%): {zero:.2f}\n")
            file.write(f"Sampled days: {contrail_results['sampled_flights']}\n")
            file.write(f"Annual flights represented: {contrail_results['annual_flights']}\n")
            file.write(f"Sampling standard error (tCO2e): {contrail_results['CO2e_SE']:.2f}\n")
            file.write(f"Approximate 95% sampling CI (tCO2e): [{contrail_results['CO2e_CI_lower']:.2f}, {contrail_results['CO2e_CI_upper']:.2f}]\n")

    print(f"{method} numerical results saved to {numerical_file}")



if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python main.py path/to/data")

    main(sys.argv[1], advanced=False)
    main(sys.argv[1], advanced=True)