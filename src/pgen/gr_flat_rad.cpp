//========================================================================================
// Athena++ astrophysical MHD code, Kokkos version
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file gr_flat.cpp
//! \brief Problem generator for Cartesian flat spacetime
//!

#include <algorithm>
#include <cmath>
#include <sstream>
#include <iostream>
#include <iomanip>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cartesian_ks.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "geodesic-grid/spherical_grid.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "radiation/radiation.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "globals.hpp"
#include "units/units.hpp"

//opacity table
#include "radiation/radiation_opacity_table.hpp"
#include <fstream>

namespace{

struct tde_pgen{
  Real spin;                // black hole spin
  Real dexcise, pexcise;    // excision parameters
  Real arad;                // radiation constant

  Real d_amb;               // initial ambient density
  Real p_amb;               // initial ambient pressure

  //injection location, velocity and threshhold
  Real x1_inj, x2_inj, x3_inj;
  Real ux0_inj, ux1_inj, ux2_inj, ux3_inj;
  Real r_inj_thresh_coarse;
  Real local_dens, local_temp;
  int bc_4vel; //Use 4-velocity to set no-inflow boundary conditions
  int init_4vel; //Set 4-velocity to zero at initialization
  int rad_dom_lim; //radiation dominated limit to set internal energy
  Real arad_code; //radiation constant a in code units a'=a/a0, used for hydro only (if rad_dom_lim)

  //stream density structure
  int uniform_stream; //flag for uniform density
  Real h_stream; //scale height
  int inj_cell_debug; //flag to bookkeep injection cells

  //user amr condition
  Real amr_maxdens, amr_mindens;
  Real amr_maxd2, amr_mind2;
  Real amr_zmax;
  Real amr_r_mid, amr_r_out;
  int amrlvl_in, amrlvl_mid, amrlvl_out;
  
  Real hst_radii_1, hst_radii_2;

  //opacity table
  int n_rho;
  int n_temp;
  std::string read_rho_grid_name;
  std::string read_temp_grid_name;
  std::string read_kappa_name;
  std::string read_kappa_ross_name;
  std::string read_kappa_planck_name;

  //mdot table, everything is on Host
  int user_fallback_rate; //flag for tabulated fallback rate
  std::string read_mdot_tab_name; //mdot table name
  int n_mdot; //length of mdot table
  Real mdot_norm; //normalization factor found by setting rho=1.0 in ghots injection zones
  // std::vector<Real> mdot_t_data;  // time grid [days or code units]
  // std::vector<Real> mdot_data;    // mdot grid

  //units 
  Real m_unit, l_unit, t_unit;

};
tde_pgen tde;
//these remains in name space
std::vector<Real> mdot_t_data;  // time grid [days or code units]
std::vector<Real> mdot_data;    // mdot grid

//function on host to interpolate fallback rate table
void GetMdot(const tde_pgen &tde, Real t_now, Real &mdot_now);

KOKKOS_INLINE_FUNCTION
static void GetBoyerLindquistCoordinates(Real spin,
                                         Real x1, Real x2, Real x3,
                                         Real *pr, Real *ptheta, Real *pphi);

}//namesapce

// prototypes for user-defined BCs and error functions
void FixedStreamInflow(Mesh *pm);

// prototype for custom history function
void TDEFluxes(HistoryData *pdata, Mesh *pm);

//user-defined amr condition
static void RefinementCondition(MeshBlockPack* pmbp);

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem_()
//! \brief Problem Generator for spherical tde stream problem

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;

  // Is radiation enabled?
  const bool is_radiation_enabled = (pmbp->prad != nullptr);

  // Get units for later use
  const bool are_units_enabled = pin->DoesBlockExist("units");
  if (!are_units_enabled) std::cerr<<"units block is not included in input file"<<std::endl;
  tde.l_unit = pmbp->punit->length_cgs();
  tde.m_unit = pmbp->punit->mass_cgs();
  tde.t_unit = pmbp->punit->time_cgs();

  // Get spin of black hole
  tde.spin = pmbp->pcoord->coord_data.bh_spin;
  const Real r_excise = pmbp->pcoord->coord_data.rexcise;

  // Get excision parameters
  tde.dexcise = pmbp->pcoord->coord_data.dexcise;
  tde.pexcise = pmbp->pcoord->coord_data.pexcise;

  // ambient gas 
  tde.p_amb   = pin->GetOrAddReal("problem", "p_amb", 1.0e-10);
  tde.d_amb   = pin->GetOrAddReal("problem", "d_amb", 1.0e-10);

  //injection point
  tde.x1_inj = pin->GetReal("problem", "x1_inj");
  tde.x2_inj = pin->GetReal("problem", "x2_inj");
  tde.x3_inj = pin->GetReal("problem", "x3_inj");
  tde.ux0_inj = pin->GetReal("problem", "ux0_inj");
  tde.ux1_inj = pin->GetReal("problem", "ux1_inj");
  tde.ux2_inj = pin->GetReal("problem", "ux2_inj");
  tde.ux3_inj = pin->GetReal("problem", "ux3_inj");
  tde.local_dens = pin->GetReal("problem", "local_dens");
  tde.local_temp = pin->GetReal("problem", "local_temp");
  tde.r_inj_thresh_coarse = pin->GetReal("problem", "r_inj_thresh_coarse");
  tde.hst_radii_1 = pin->GetOrAddReal("problem", "hst_radii_1", 100.0);
  tde.hst_radii_2 = pin->GetOrAddReal("problem", "hst_radii_2", 80.0);
  //user amr condition
  if (pmy_mesh_->adaptive) {
    tde.amr_maxdens = pin->GetReal("problem", "amr_maxdens");
    tde.amr_mindens = pin->GetReal("problem", "amr_mindens");
    tde.amr_maxd2   = pin->GetReal("problem", "amr_maxd2");
    tde.amr_mind2   = pin->GetReal("problem", "amr_mind2");
    tde.amr_zmax    = pin->GetReal("problem", "amr_zmax");
    tde.amr_r_mid   = pin->GetReal("problem", "amr_r_mid");
    tde.amr_r_out   = pin->GetReal("problem", "amr_r_out");
    tde.amrlvl_in   = pin->GetInteger("problem", "amrlvl_in");
    tde.amrlvl_mid  = pin->GetInteger("problem", "amrlvl_mid");
    tde.amrlvl_out  = pin->GetInteger("problem", "amrlvl_out");

    //check AMR level-cap parameters
    int maxlvl = pmy_mesh_->max_level - pmy_mesh_->root_level;
    if (tde.amr_r_mid >= tde.amr_r_out) {
      std::cerr << "### FATAL ERROR on rank " << global_variable::my_rank
                << " in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Require amr_r_mid < amr_r_out, but amr_r_mid="
                << tde.amr_r_mid << " amr_r_out=" << tde.amr_r_out << std::endl;
      exit(EXIT_FAILURE);
    }
    if (tde.amrlvl_in  < 0 || tde.amrlvl_in  > maxlvl ||
        tde.amrlvl_mid < 0 || tde.amrlvl_mid > maxlvl ||
        tde.amrlvl_out < 0 || tde.amrlvl_out > maxlvl) {
      std::cerr << "### FATAL ERROR on rank " << global_variable::my_rank
                << " in " << __FILE__ << " at line " << __LINE__
                << std::endl << "amrlvl_in/mid/out must be within [0," << maxlvl
                << "], but are " << tde.amrlvl_in << "/" << tde.amrlvl_mid << "/"
                << tde.amrlvl_out << std::endl;
      exit(EXIT_FAILURE);
    }
    if (tde.amrlvl_in < tde.amrlvl_mid || tde.amrlvl_mid < tde.amrlvl_out) {
      std::cerr << "### FATAL ERROR on rank " << global_variable::my_rank
                << " in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Require amrlvl_in >= amrlvl_mid >= amrlvl_out, but "
                << "are " << tde.amrlvl_in << "/" << tde.amrlvl_mid << "/"
                << tde.amrlvl_out << std::endl;
      exit(EXIT_FAILURE);
    }
    if ((tde.amrlvl_in - tde.amrlvl_mid) > 1 || (tde.amrlvl_mid - tde.amrlvl_out) > 1) {
      std::cerr << "### FATAL ERROR on rank " << global_variable::my_rank
                << " in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Adjacent amrlvl_* must differ by at most 1 to respect "
                << "2:1 nesting, but are " << tde.amrlvl_in << "/" << tde.amrlvl_mid
                << "/" << tde.amrlvl_out << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  //stream structure
  tde.uniform_stream = pin->GetOrAddInteger("problem", "uniform_stream", 1);
  tde.h_stream = pin->GetOrAddReal("problem", "h_stream", 0.01);
  tde.inj_cell_debug = pin->GetOrAddInteger("problem", "inj_cell_debug", 0);
  tde.bc_4vel = pin->GetOrAddInteger("problem", "bc_4vel", 0);
  tde.init_4vel = pin->GetOrAddInteger("problem", "init_4vel", 0);
  tde.rad_dom_lim = pin->GetOrAddInteger("problem", "rad_dom_lim", 0);
  tde.arad_code = pin->GetOrAddReal("problem", "arad_code", 0.0);

  //if radiation
  if (pmbp->prad != nullptr){
    tde.arad = pmbp->prad->arad;
    tde.n_rho = pin->GetInteger("problem","n_rho");
    tde.n_temp = pin->GetInteger("problem","n_temp");
    tde.read_rho_grid_name = pin->GetOrAddString("problem","rho_grid_name","");
    tde.read_temp_grid_name = pin->GetOrAddString("problem","temp_grid_name","");
    tde.read_kappa_name = pin->GetOrAddString("problem","kappa_name","");
    tde.read_kappa_ross_name = pin->GetOrAddString("problem","kappa_ross_name","");
    tde.read_kappa_planck_name = pin->GetOrAddString("problem","kappa_planck_name","");
    
    // Opacity for gas below the table's rho_min (see radiation_opacities.hpp).
    //   kappa_floor            [cm^2/g]  absorption = emission opacity of the filler
    //   kappa_floor_cap_planck [bool]    if true, use min(kappa_floor, kappa_P(rho_min,T))
    // Read here (before the restart return) so both can be changed at a restart.
    pmbp->prad->kappa_floor_cgs =
        pin->GetOrAddReal("problem","kappa_floor",1.0e-6);
    pmbp->prad->kappa_floor_cap_planck =
        pin->GetOrAddBoolean("problem","kappa_floor_cap_planck",true);
    if (global_variable::my_rank == 0) {
      std::cout << "Below-rho_min opacity floor: kappa_floor = "
                << pmbp->prad->kappa_floor_cgs << " cm^2/g, cap at kappa_P(rho_min,T) = "
                << (pmbp->prad->kappa_floor_cap_planck ? "on" : "off") << std::endl;
    }
  }

  //if using user defined fallback rate
  tde.user_fallback_rate = pin->GetOrAddInteger("problem", "user_fallback_rate", 0);
  //tde.read_mdot_tday_tab_name = pin->GetOrAddString("problem","read_mdot_tday_tab_name","");
  tde.read_mdot_tab_name = pin->GetOrAddString("problem","read_mdot_tab_name","");
  tde.n_mdot = pin->GetOrAddInteger("problem", "n_mdot", 1);
  tde.mdot_norm = pin->GetOrAddReal("problem", "mdot_norm", 1.0);

  ////check MPI tag size bound
  //int ub, flag;
  //MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &ub, &flag);
  //if(flag) printf("MPI_TAG_UB = %d\n", ub);

  // set user boundary bondition, effective is diode in three directions now
  user_bcs_func = FixedStreamInflow;

  // Spherical Grid for user-defined history, copied from gr_torus
  // DISABLED: spherical grids no longer constructed; TDEFluxes measures mass fluxes
  // directly on the boundary faces instead.
//  auto &grids = spherical_grids;
//  const Real rflux = (is_radiation_enabled) ? ceil(r_excise + 1.0) : 1.0 + sqrt(1.0 - SQR(tde.spin)); //?
//  int sph_grid_level = 6;
//  grids.push_back(std::make_unique<SphericalGrid>(pmbp, sph_grid_level, rflux)); //spherical grid level is 5 levels
//  // NOTE(@pdmullen): Enroll additional radii for flux analysis by
//  // pushing back the grids vector with additional SphericalGrid instances
//  grids.push_back(std::make_unique<SphericalGrid>(pmbp, sph_grid_level, tde.hst_radii_1));
//  grids.push_back(std::make_unique<SphericalGrid>(pmbp, sph_grid_level, tde.hst_radii_2));

  user_hist_func = TDEFluxes;
  user_ref_func  = RefinementCondition;

  //-------------------------------
  // load opacity table, write them into an opacitydata instance, so all devices can access to them
  if (is_radiation_enabled && pmbp->prad->user_opacity) {
    OpacityData& data = OpacityData::GetInstance();
    //OpacityTable& tab = data.table_host; //tab is the object on host
    
    int n_rho = tde.n_rho;
    int n_temp = tde.n_temp;
    
    //assign shape to opacity table instance
    data.n_rho = n_rho;
    data.n_temp = n_temp;
    
    //prepare buffer arrays to store read-in data
    HostArray1D<Real> combine_temp_grid("combine_temp_grid", n_temp);
    HostArray1D<Real> combine_rho_grid("combine_rho_grid", n_rho);
    HostArray2D<Real> combine_ross_table("combine_ross_table", n_temp, n_rho);
    HostArray2D<Real> combine_planck_table("combine_planck_table", n_temp, n_rho);
    
    // Read file into std::vector<Real> rho_vec, temp_vec, kappa_vec
    if (!tde.read_kappa_name.empty()){

      std::ifstream fin(tde.read_kappa_name);
      if (!fin.is_open()) {
        std::cerr << "### FATAL ERROR on rank " << global_variable::my_rank
                  << " in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Error opening opacity file "
                  << tde.read_kappa_name << std::endl;
        exit(EXIT_FAILURE);
      }

      // skip first two integers
      int n_rho_read, n_temp_read;
      fin >> n_temp_read >> n_rho_read;
   
      // quick sanity check
      if (n_rho_read!=n_rho){
        std::cerr << "### FATAL ERROR on rank " << global_variable::my_rank
                  << " in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "opacity file n_rho is:" << n_rho_read
                  << ", but input file n_rho is:" << n_rho << std::endl;
        exit(EXIT_FAILURE);
      }
      if (n_temp_read!=n_temp){
        std::cerr << "### FATAL ERROR on rank " << global_variable::my_rank
                  << " in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "opacity file n_temp is:" << n_temp_read
                  << ", but input file n_temp is:" << n_temp << std::endl;
        exit(EXIT_FAILURE);
      }

      // load temperature grid
      for (int i = 0; i < n_temp; ++i) {
        fin >> combine_temp_grid(i);
      }

      // load density grid
      for (int i = 0; i < n_rho; ++i) {
        fin >> combine_rho_grid(i);
      }

      // Rosseland opacity table
      for (int j = 0; j < n_temp; ++j) {
        for (int i = 0; i < n_rho; ++i) {
         fin >> combine_ross_table(j, i);
        }
      }

      // Planck opacity table
      for (int j = 0; j < n_temp; ++j) {
        for (int i = 0; i < n_rho; ++i) {
          fin >> combine_planck_table(j, i);
        }
      }

      fin.close();

    }//if kappa_name_is_empty

    // Allocatedebice  Kokkos views
    data.rho_grid  = Kokkos::View<Real*>("rho_grid", n_rho);
    data.temp_grid = Kokkos::View<Real*>("temp_grid", n_temp);
    data.kappa_ross = Kokkos::View<Real**>("kappa_ross", n_temp, n_rho);
    data.kappa_planck = Kokkos::View<Real**>("kappa_planck", n_temp, n_rho);

    // Create host mirrors and deep_copy 
    auto rho_host  = Kokkos::create_mirror_view(data.rho_grid);
    auto temp_host = Kokkos::create_mirror_view(data.temp_grid);
    auto kappa_ross_host  = Kokkos::create_mirror_view(data.kappa_ross);
    auto kappa_planck_host  = Kokkos::create_mirror_view(data.kappa_planck);

    // fill in the rho_host, temp_host, kappa_ross_host and kappa_planck_host
    for (int i = 0; i < n_temp; ++i) {
      temp_host(i) = combine_temp_grid(i);
    }
    for (int i = 0; i < n_rho; ++i) {
      rho_host(i) = combine_rho_grid(i);
    }
    for (int j = 0; j < n_temp; ++j) {
      for (int i = 0; i < n_rho; ++i) {
        kappa_ross_host(j,i) = combine_ross_table(j, i);
      }
    }
    for (int j = 0; j < n_temp; ++j) {
      for (int i = 0; i < n_rho; ++i) {
        kappa_planck_host(j,i) = combine_planck_table(j, i);
      }
    }

    // Precompute log-space grid parameters for uniform-log lookup
    Real log_tmin    = std::log10(temp_host(0));
    Real log_tmax    = std::log10(temp_host(n_temp - 1));
    Real log_rhomin  = std::log10(rho_host(0));
    Real log_rhomax  = std::log10(rho_host(n_rho  - 1));
    Real inv_dlogT   = (Real)(n_temp - 1) / (log_tmax   - log_tmin  );
    Real inv_dlogrho = (Real)(n_rho  - 1) / (log_rhomax - log_rhomin);

    // Uniform-log-spacing check
    Real tol = 1e-4;
    Real dlogT_expected = 1.0 / inv_dlogT;
    Real dlogR_expected = 1.0 / inv_dlogrho;
    for (int i = 1; i < n_temp; ++i) {
      Real d = std::log10(temp_host(i)) - std::log10(temp_host(i-1));
      if (std::fabs(d - dlogT_expected) > tol) {
        std::cerr << "### FATAL ERROR on rank " << global_variable::my_rank
                  << " in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "opacity temp_grid is not uniform in log10 (at i="
                  << i << ", d=" << d << ", expected=" << dlogT_expected << ")"
                  << std::endl;
        exit(EXIT_FAILURE);
      }
    }
    for (int i = 1; i < n_rho; ++i) {
      Real d = std::log10(rho_host(i)) - std::log10(rho_host(i-1));
      if (std::fabs(d - dlogR_expected) > tol) {
        std::cerr << "### FATAL ERROR on rank " << global_variable::my_rank
                  << " in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "opacity rho_grid is not uniform in log10 (at i="
                  << i << ", d=" << d << ", expected=" << dlogR_expected << ")"
                  << std::endl;
        exit(EXIT_FAILURE);
      }
    }

    data.log_tmin    = log_tmin;
    data.log_rhomin  = log_rhomin;
    data.inv_dlogT   = inv_dlogT;
    data.inv_dlogrho = inv_dlogrho;

    // Store log10(kappa) in place: interpolation is log-space bilinear
    for (int j = 0; j < n_temp; ++j) {
      for (int i = 0; i < n_rho; ++i) {
        kappa_ross_host(j,i)   = std::log10(kappa_ross_host(j,i));
        kappa_planck_host(j,i) = std::log10(kappa_planck_host(j,i));
      }
    }

    /*// SANITY CHECK
    if (global_variable::my_rank == 0) {
    std::cout << "[opcheck loader] n_temp=" << n_temp << " n_rho=" << n_rho
              << " log_tmin=" << log_tmin << " log_tmax=" << log_tmax
              << " log_rhomin=" << log_rhomin << " log_rhomax=" << log_rhomax
              << " inv_dlogT=" << inv_dlogT << " inv_dlogrho=" << inv_dlogrho
              << " dlogT=" << dlogT_expected << " dlogR=" << dlogR_expected
              << " low_rho_threshold_cgs=" << pmbp->prad->low_rho_threshold_cgs
              << " low_temp_threshold_cgs=" << pmbp->prad->low_temp_threshold_cgs
              << std::endl;
    std::cout << "[opcheck loader] sample log10 kappas: "
              << "log kR(0,0)="      << kappa_ross_host(0,0)
              << " log kR(nt-1,0)="  << kappa_ross_host(n_temp-1,0)
              << " log kR(0,nr-1)="  << kappa_ross_host(0,n_rho-1)
              << " log kR(nt-1,nr-1)=" << kappa_ross_host(n_temp-1,n_rho-1)
              << std::endl;
     }
    // END SANITY CHECK */



    
    // copy to instance
    Kokkos::deep_copy(data.rho_grid,  rho_host);
    Kokkos::deep_copy(data.temp_grid, temp_host);
    Kokkos::deep_copy(data.kappa_ross, kappa_ross_host);
    Kokkos::deep_copy(data.kappa_planck, kappa_planck_host);

    // // Claude wrote this debugging block, verify opacity table loaded correctly on device
    // auto dbg_rho_grid  = data.rho_grid;
    // auto dbg_temp_grid = data.temp_grid;
    // int  dbg_n_rho = data.n_rho;
    // int  dbg_n_temp = data.n_temp;
    // Kokkos::parallel_for("debug_opacity", 1, KOKKOS_LAMBDA(int) {
    //     printf("GPU opacity: n_rho=%d n_temp=%d rho0=%g T0=%g\n",
    //            dbg_n_rho, dbg_n_temp,
    //            dbg_rho_grid(0), dbg_temp_grid(0));
    // });
    // Kokkos::fence("after debug_opacity");
  }//end if radiation enabled and user opacity
    
  //-------------------------------------
  // load mdot table if any
  if (tde.user_fallback_rate){
    
    int n_mdot = tde.n_mdot;
    
    //prepare buffer arrays to store read-in data
    HostArray1D<Real> mdot_t_grid("mdot_t_grid", n_mdot);
    HostArray1D<Real> mdot_grid("mdot_grid", n_mdot);
    
    // Read file 
    if (!tde.read_mdot_tab_name.empty()){

      std::ifstream fin(tde.read_mdot_tab_name);
      if (!fin.is_open()) {
        std::cerr << "Error opening fallback rate file" << tde.read_mdot_tab_name<<std::endl;
        return;
      }

      // load tday grid
      for (int i = 0; i < n_mdot; ++i) {
        fin >> mdot_t_grid(i);
      }

      // load mdot grid
      for (int i = 0; i < n_mdot; ++i) {
        fin >> mdot_grid(i);
      }

      fin.close();

    }//end if mdot_name_is_empty

    // load the read-in table to tde structure
    mdot_t_data.resize(n_mdot);
    mdot_data.resize(n_mdot);
    for (int i = 0; i < n_mdot; ++i) {
      mdot_t_data[i] = mdot_t_grid(i);
      mdot_data[i]   = mdot_grid(i);
    }

    /*//debugging, check mdot read
    if (global_variable::my_rank==0){
      std::cout << "[mdot table] n_mdot=" << n_mdot << std::endl;
      std::cout << "[mdot table] first few rows (t_day, mdot_msunyr):" << std::endl;
      for (int i = 0; i < 10; ++i) {
        std::cout << "  i=" << i << "  t=" << mdot_t_data[i] << "  mdot=" << mdot_data[i] << std::endl;
      }
    }//end debug*/

  }

  //-------------------------------------

  // return if restart
  if (restart) return;

  // capture variables for the kernel
  auto &indcs = pmy_mesh_->mb_indcs;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;
  int &nscalars = pmbp->phydro->nscalars;
  int &nhydro = pmbp->phydro->nhydro;
  auto &coord = pmbp->pcoord->coord_data;

  auto &size = pmbp->pmb->mb_size;

  //extract radiation parameters
  int nangles_;
  int nang1;
  DualArray2D<Real> nh_c_;
  DvceArray6D<Real> norm_to_tet_, tet_c_, tetcov_c_;
  DvceArray5D<Real> i0_;
  if (is_radiation_enabled){
    nang1 = (pmbp->prad->prgeo->nangles-1);
    nangles_ = pmbp->prad->prgeo->nangles;
    nh_c_ = pmbp->prad->nh_c;
    norm_to_tet_ = pmbp->prad->norm_to_tet;
    tet_c_ = pmbp->prad->tet_c;
    tetcov_c_ = pmbp->prad->tetcov_c;
    i0_ = pmbp->prad->i0;
  }
  
  // initialize Hydro variables ----------------------------------------------------------
  if (pmbp->phydro != nullptr) {
    auto &w0_ = pmbp->phydro->w0;
    auto &u0_ = pmbp->phydro->u0;
    auto tde_ = tde;
    Real g_gamma = pmbp->phydro->peos->eos_data.gamma;

    par_for("pgen_tde",DevExeSpace(),0,(pmbp->nmb_thispack-1),ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m,int k,int j,int i) {
      Real &x1min = size.d_view(m).x1min;
      Real &x1max = size.d_view(m).x1max;
      int nx1 = indcs.nx1;
      Real x1v = CellCenterX(i-is, nx1, x1min, x1max);

      Real &x2min = size.d_view(m).x2min;
      Real &x2max = size.d_view(m).x2max;
      int nx2 = indcs.nx2;
      Real x2v = CellCenterX(j-js, nx2, x2min, x2max);

      Real &x3min = size.d_view(m).x3min;
      Real &x3max = size.d_view(m).x3max;
      int nx3 = indcs.nx3;
      Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);

      Real &dx1 = size.d_view(m).dx1;
      Real &dx2 = size.d_view(m).dx2;
      Real &dx3 = size.d_view(m).dx3;

      // Extract metric and inverse
      Real glower[4][4], gupper[4][4];
      ComputeMetricAndInverse(x1v, x2v, x3v, coord.is_minkowski, coord.bh_spin,
            glower, gupper);

      //Real rad = std::sqrt(SQR(x1v) + SQR(x2v) + SQR(x3v));

      Real den = tde_.d_amb;
      Real pres = tde_.p_amb;

      // To be consistent with the excision algorithm,
      // we have to recalculate r; we try to avoid excising cells within the horizon which
      // might have a corner sticking out of the horizon.
      Real r_exc, theta_exc, phi_exc;
      GetBoyerLindquistCoordinates(tde_.spin, x1v + copysign(0.5*dx1,x1v),
                                      x2v + copysign(0.5*dx2,x2v),
                                      x3v + copysign(0.5*dx3,x3v), &r_exc,
                                      &theta_exc, &phi_exc);
      
      if (r_exc < 1.0) {
        den = tde_.dexcise;
        pres = tde_.pexcise;
      }

      //MRM: transform to normal frame, like gr_torus;L406
      //xs: write a general function to handle frame transformation between u0, u1, u2, u3 -> uu0, uu1, uu2, uu3?
      //xs: currently use the quadratic form as gr_bondi:L282

      Real uu1 = 0.0, uu2 = 0.0 , uu3 = 0.0;
      if (tde_.init_4vel){ //zero velocity in the coordinate frame
        Real u1 = 0.0;
        Real u2 = 0.0;
        Real u3 = 0.0; 
        Real tmp = glower[1][1]*u1*u1 + 2.0*glower[1][2]*u1*u2 + 2.0*glower[1][3]*u1*u3
               + glower[2][2]*u2*u2 + 2.0*glower[2][3]*u2*u3
               + glower[3][3]*u3*u3;
        Real gammasq = 1.0 + tmp;
        Real b = glower[0][1]*u1 + glower[0][2]*u2 + glower[0][3]*u3;
        Real u0 = (-b - sqrt(fmax(SQR(b) - glower[0][0]*gammasq, 0.0)))/glower[0][0];
   
        uu1 = u1 - gupper[0][1]/gupper[0][0] * u0;
        uu2 = u2 - gupper[0][2]/gupper[0][0] * u0;
        uu3 = u3 - gupper[0][3]/gupper[0][0] * u0;
      }
      
      w0_(m,IDN,k,j,i) = den;
      w0_(m,IVX,k,j,i) = uu1;
      w0_(m,IVY,k,j,i) = uu2;
      w0_(m,IVZ,k,j,i) = uu3;
      w0_(m,IEN,k,j,i) = pres/(g_gamma-1.0);
      
      if (is_radiation_enabled){//copied from gr_torus.cpp, initialize radiation intensity
        Real temp_init = pres/den;
        Real urad = tde_.arad * SQR(SQR(temp_init));

        // //no initial velocity
        // Real uu1 = 0.0;
        // Real uu2 = 0.0;
        // Real uu3 = 0.0;

        Real q = glower[1][1]*uu1*uu1 + 2.0*glower[1][2]*uu1*uu2 + 2.0*glower[1][3]*uu1*uu3
          + glower[2][2]*uu2*uu2 + 2.0*glower[2][3]*uu2*uu3
          + glower[3][3]*uu3*uu3;
        Real uu0 = sqrt(1.0 + q);
        Real u_tet_[4]; //velocity in tetrad frame
        u_tet_[0] = (norm_to_tet_(m,0,0,k,j,i)*uu0 + norm_to_tet_(m,0,1,k,j,i)*uu1 +
               norm_to_tet_(m,0,2,k,j,i)*uu2 + norm_to_tet_(m,0,3,k,j,i)*uu3);
        u_tet_[1] = (norm_to_tet_(m,1,0,k,j,i)*uu0 + norm_to_tet_(m,1,1,k,j,i)*uu1 +
               norm_to_tet_(m,1,2,k,j,i)*uu2 + norm_to_tet_(m,1,3,k,j,i)*uu3);
        u_tet_[2] = (norm_to_tet_(m,2,0,k,j,i)*uu0 + norm_to_tet_(m,2,1,k,j,i)*uu1 +
               norm_to_tet_(m,2,2,k,j,i)*uu2 + norm_to_tet_(m,2,3,k,j,i)*uu3);
        u_tet_[3] = (norm_to_tet_(m,3,0,k,j,i)*uu0 + norm_to_tet_(m,3,1,k,j,i)*uu1 +
               norm_to_tet_(m,3,2,k,j,i)*uu2 + norm_to_tet_(m,3,3,k,j,i)*uu3);

  
        // Go through each angle
        for (int n=0; n<nangles_; ++n) {
          // Calculate direction in fluid frame
          Real un_t = (u_tet_[1]*nh_c_.d_view(n,1) + u_tet_[2]*nh_c_.d_view(n,2) +
                 u_tet_[3]*nh_c_.d_view(n,3)); //nh_c_ 
          Real n0_f = u_tet_[0]*nh_c_.d_view(n,0) - un_t; //fluid 
           
          //// Calculate intensity in tetrad frame
          Real n0 = tet_c_(m,0,0,k,j,i); 
          Real n_0 = 0.0;
          for (int d=0; d<4; ++d) {  
            n_0 += tetcov_c_(m,d,0,k,j,i)*nh_c_.d_view(n,d);  
          }
          //printf("m:%d, n:%d, k:%d, j:%d, i:%d, n0:%g, n_0:%g, n0_f:%g, urad:%g, \n", m, n , k, j,i, n0, n_0, n0_f, urad); 
          i0_(m,n,k,j,i) = n0*n_0*(urad/(4.0*M_PI))/SQR(SQR(n0_f));//cons
        }
  
      }

      // uniformly fill all scalars to have equal concentration
      for (int n=nhydro; n<(nhydro+nscalars); ++n) {
        w0_(m,n,k,j,i) = 0.0;
        u0_(m,n,k,j,i) = 0.0 * den;
      }
      
      }//ijk
     );//par for


    // Convert primitives to conserved
    pmbp->phydro->peos->PrimToCons(w0_, pmbp->phydro->u0, is, ie, js, je, ks, ke);
  }  // End initialization Hydro variables

  // initialize MHD variables ------------------------------------------------------------
  // if (pmbp->pmhd != nullptr) {
  // }

  return;
}


//----------------------------------------------------------------------------------------
//! \fn FixedStreamInflow
//  \brief Sets boundary condition on surfaces of computational domain

void FixedStreamInflow(Mesh *pm) {
  auto &indcs = pm->mb_indcs;
  auto &size = pm->pmb_pack->pmb->mb_size;
  auto &coord = pm->pmb_pack->pcoord->coord_data;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;  int &ie  = indcs.ie;
  int &js = indcs.js;  int &je  = indcs.je;
  int &ks = indcs.ks;  int &ke  = indcs.ke;
  auto &mb_bcs = pm->pmb_pack->pmb->mb_bcs;
  auto tde_ = tde;

  int nmb = pm->pmb_pack->nmb_thispack;
  auto u0_ = pm->pmb_pack->phydro->u0;
  auto w0_ = pm->pmb_pack->phydro->w0;
  Real g_gamma = pm->pmb_pack->phydro->peos->eos_data.gamma;

  int nvars;
  int nvars_hyd_mhd;
  if (pm->pmb_pack->phydro != nullptr) {
    nvars = pm->pmb_pack->phydro->nhydro + pm->pmb_pack->phydro->nscalars;
    nvars_hyd_mhd = pm->pmb_pack->phydro->nhydro;
  } else if (pm->pmb_pack->pmhd != nullptr) {
    nvars = pm->pmb_pack->pmhd->nmhd + pm->pmb_pack->pmhd->nscalars;
    nvars_hyd_mhd =  pm->pmb_pack->pmhd->nmhd;
  } 

  // intensity array and n_angle if radiation is enabled
  const bool is_radiation_enabled = (pm->pmb_pack->prad != nullptr);
  DvceArray5D<Real> i0_; int nang1;
  if (is_radiation_enabled) {
    i0_ = pm->pmb_pack->prad->i0;
    nang1 = pm->pmb_pack->prad->prgeo->nangles - 1;
  }

  pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,is-ng,is,0,(n2-1),0,(n3-1)); //also do cons2prim in innermost/outermost active cell
  pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,ie,ie+ng,0,(n2-1),0,(n3-1)); //since we use it to set the ghost zones

  // mass fallback rate normalization
  Real mdot_now_code = 1.0; //actual mdot in code unit
  if (tde.user_fallback_rate){
    Real time_now_code = pm->time;
    GetMdot(tde_, time_now_code, mdot_now_code);

    /*//debug
    if (global_variable::my_rank==0){
      Real t_day = pm->time * tde_.t_unit / 3600.0 / 24.0;
      std::cout << "[GetMdot] t_code=" << pm->time
                << "  t_day=" << t_day
                << "  mdot_now_code=" << mdot_now_code << std::endl;
      //check a random mdot
      Real t_test = 6000; //in code unit
      Real mdot_test = 1.0;
      GetMdot(tde_, t_test, mdot_test);
      std::cout << "  testing t_test=" << t_test
                << "  mdot_test=" << mdot_test << std::endl;
    }//debug*/
  }

  // additional blocks to bookkeep injection cells, 
  // store injection cells in device array then copy to host, then print
  // adapt to PVC nodes (cannot use printf or std::cout within par_for loop)
  int max_inj = nmb * n2 * n3 * ng;
  DvceArray2D<Real> inj_cells("inj_cells", (tde_.inj_cell_debug ? max_inj : 1), 5);
  Kokkos::View<int, DevMemSpace> counter("counter");
  Kokkos::deep_copy(counter, 0);

  par_for("fixed_x1", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(n2-1),0,(ng-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // inner x1 boundary
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX((is-i-1)-is, indcs.nx1, x1min, x1max); //gz are -1,-2 (16x16x16). Q is, with gz metric, would az uui represent an inflow

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    //Real rho, internal energy, uu1, uu2, uu3;
    if (mb_bcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user) {
      //ComputePrimitiveSingle(x1v,x2v,x3v,coord,bondi_,rho,pgas,uu1,uu2,uu3);
      
      w0_(m,IDN,k,j,is-i-1) = w0_(m,IDN,k,j,is); 
      w0_(m,IEN,k,j,is-i-1) = w0_(m,IEN,k,j,is);
      

      if (tde_.bc_4vel){ //use 4-velocity to determine inflow
        Real glower[4][4], gupper[4][4];
        // Extract metric and inverse
        ComputeMetricAndInverse(x1v, x2v, x3v, coord.is_minkowski, coord.bh_spin,
              glower, gupper);
        Real uu1 = w0_(m,IM1,k,j,is);
        Real uu2 = w0_(m,IM2,k,j,is);
        Real uu3 = w0_(m,IM3,k,j,is);
        Real q = glower[1][1]*uu1*uu1 +2.0*glower[1][2]*uu1*uu2 +2.0*glower[1][3]*uu1*uu3
                 + glower[2][2]*uu2*uu2 +2.0*glower[2][3]*uu2*uu3
                 + glower[3][3]*uu3*uu3;
        Real alpha = sqrt(-1.0/gupper[0][0]);
        Real gamma = sqrt(1.0 + q);
        Real u0 = gamma / alpha;
        Real u1 = uu1 + gupper[0][1]/gupper[0][0] * u0;
        Real u2 = uu2 + gupper[0][2]/gupper[0][0] * u0;
        Real u3 = uu3 + gupper[0][3]/gupper[0][0] * u0;

        if (u1 > 0.0){
          Real u1new = 0.0;
          Real tmp = glower[1][1]*u1new*u1new + 2.0*glower[1][2]*u1new*u2 + 2.0*glower[1][3]*u1new*u3
                   + glower[2][2]*u2*u2 + 2.0*glower[2][3]*u2*u3
                   + glower[3][3]*u3*u3;
          Real gammasq = 1.0 + tmp;
          Real b = glower[0][1]*u1new + glower[0][2]*u2 + glower[0][3]*u3;
          Real u0new = (-b - sqrt(fmax(SQR(b) - glower[0][0]*gammasq, 0.0)))/glower[0][0];
   
          uu1 = u1new - gupper[0][1]/gupper[0][0] * u0new;
          uu2 = u2 - gupper[0][2]/gupper[0][0] * u0new;
          uu3 = u3 - gupper[0][3]/gupper[0][0] * u0new;
        }
        w0_(m,IM1,k,j,is-i-1) = uu1;
        w0_(m,IM2,k,j,is-i-1) = uu2;
        w0_(m,IM3,k,j,is-i-1) = uu3;
      
      }else{ //use normal frame velocity to determine inflow
        w0_(m,IM1,k,j,is-i-1) = fmin(0.0, w0_(m,IM1,k,j,is));
        w0_(m,IM2,k,j,is-i-1) = w0_(m,IM2,k,j,is);
        w0_(m,IM3,k,j,is-i-1) = w0_(m,IM3,k,j,is);
      }
    }//close inner x1 boundary

    // outer x1 boundary
    x1v = CellCenterX((ie+i+1)-is, indcs.nx1, x1min, x1max); //gz are 16,17 ith (16x16x16)

    if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
      
      Real glower[4][4], gupper[4][4];
      ComputeMetricAndInverse(x1v, x2v, x3v, coord.is_minkowski, coord.bh_spin, glower, gupper);
      
      Real r_now = std::sqrt(SQR(x1v) + SQR(x2v) + SQR(x3v)); //MR: Change for spinning BHs (would also need to change xinj script) ? 
      Real dr_now = std::sqrt(SQR(x1v - tde_.x1_inj) + SQR(x2v - tde_.x2_inj) + SQR(x3v - tde_.x3_inj));
      if (dr_now <= tde_.r_inj_thresh_coarse){
  
        //check density flag
        Real dens_now = tde_.local_dens * (mdot_now_code/tde_.mdot_norm);
        if (tde_.uniform_stream==0){
          dens_now = dens_now * std::exp(-std::pow(dr_now/tde_.h_stream, 2)/2.0);
        }
        //printf("x1v:%g, x2v:%g, x3v:%g, x1inj:%g, x2inj:%g, x3inj:%g, rnow:%g, dr_now:%g, dens_now:%g\n", x1v, x2v, x3v, tde_.x1_inj, tde_.x2_inj, tde_.x3_inj, r_now, dr_now, dens_now);
        if (tde_.inj_cell_debug == 1){
          //Claude suggested using atomic_fetch to make sure each thread has its own writting
          int idx = Kokkos::atomic_fetch_add(&counter(), 1);
          if (idx < max_inj) {
            inj_cells(idx, 0) = x1v;
            inj_cells(idx, 1) = x2v;
            inj_cells(idx, 2) = x3v;
            inj_cells(idx, 3) = dr_now;
            inj_cells(idx, 4) = dens_now;
          }

        }//debug block

    	//MRM: similarly here, vxi_inj is calculated by geodesics.py, which are in coordinate frame, transform to normal frame
    	//xs: x1v is ghost cell value, but x2v, x3v still active cell center, should be fine, similar to L430
    	Real u1 = tde_.ux1_inj, u2 = tde_.ux2_inj, u3 = tde_.ux3_inj;
    	Real tmp = glower[1][1]*u1*u1 + 2.0*glower[1][2]*u1*u2 + 2.0*glower[1][3]*u1*u3
    	         + glower[2][2]*u2*u2 + 2.0*glower[2][3]*u2*u3
    	         + glower[3][3]*u3*u3;
    	Real gammasq = 1.0 + tmp;
    	Real b = glower[0][1]*u1 + glower[0][2]*u2 + glower[0][3]*u3;
    	Real u0 = (-b - sqrt(fmax(SQR(b) - glower[0][0]*gammasq, 0.0)))/glower[0][0];
    	Real uu1 = u1 - gupper[0][1]/gupper[0][0] * u0;
    	Real uu2 = u2 - gupper[0][2]/gupper[0][0] * u0;
    	Real uu3 = u3 - gupper[0][3]/gupper[0][0] * u0;

        Real press_stream = dens_now * tde_.local_temp;

        if (!is_radiation_enabled && tde_.rad_dom_lim){
          press_stream = dens_now*tde_.local_temp + tde_.arad_code*SQR(SQR(tde_.local_temp))/3.0;
        }

        w0_(m,IDN,k,j,(ie+i+1)) = dens_now;
        w0_(m,IEN,k,j,(ie+i+1)) = press_stream / (g_gamma-1.0);
        w0_(m,IM1,k,j,(ie+i+1)) = uu1;
        w0_(m,IM2,k,j,(ie+i+1)) = uu2;
        w0_(m,IM3,k,j,(ie+i+1)) = uu3;

	//paint injected gas with scalars
	//use the last scalar entry
	if (nvars > nvars_hyd_mhd)
	  w0_(m,nvars-1,k,j,(ie+i+1)) = 1.0;
        
      }else{//non-injection cells
        //ComputePrimitiveSingle(x1v,x2v,x3v,coord,bondi_, rho,pgas,uu1,uu2,uu3);
        w0_(m,IDN,k,j,(ie+i+1)) = w0_(m,IDN,k,j,ie);
        w0_(m,IEN,k,j,(ie+i+1)) = w0_(m,IEN,k,j,ie);

        if (tde_.bc_4vel){
          Real uu1 = w0_(m,IM1,k,j,ie);
          Real uu2 = w0_(m,IM2,k,j,ie);
          Real uu3 = w0_(m,IM3,k,j,ie);
          Real q = glower[1][1]*uu1*uu1 +2.0*glower[1][2]*uu1*uu2 +2.0*glower[1][3]*uu1*uu3
                   + glower[2][2]*uu2*uu2 +2.0*glower[2][3]*uu2*uu3
                   + glower[3][3]*uu3*uu3;
          Real alpha = sqrt(-1.0/gupper[0][0]);
          Real gamma = sqrt(1.0 + q);
          Real u0 = gamma / alpha;
          Real u1 = uu1 + gupper[0][1]/gupper[0][0] * u0;
          Real u2 = uu2 + gupper[0][2]/gupper[0][0] * u0;
          Real u3 = uu3 + gupper[0][3]/gupper[0][0] * u0;

          if (u1 < 0.0){ // inflow at outer x1
              Real u1new = 0.0;
              Real tmp = glower[1][1]*u1new*u1new + 2.0*glower[1][2]*u1new*u2 + 2.0*glower[1][3]*u1new*u3
                       + glower[2][2]*u2*u2 + 2.0*glower[2][3]*u2*u3
                       + glower[3][3]*u3*u3;
              Real gammasq = 1.0 + tmp;
              Real b = glower[0][1]*u1new + glower[0][2]*u2 + glower[0][3]*u3;
              Real u0new = (-b - sqrt(fmax(SQR(b) - glower[0][0]*gammasq, 0.0)))/glower[0][0];

              uu1 = u1new - gupper[0][1]/gupper[0][0] * u0new;
              uu2 = u2    - gupper[0][2]/gupper[0][0] * u0new;
              uu3 = u3    - gupper[0][3]/gupper[0][0] * u0new;
          }
          w0_(m,IM1,k,j,(ie+i+1)) = uu1;
          w0_(m,IM2,k,j,(ie+i+1)) = uu2;
          w0_(m,IM3,k,j,(ie+i+1)) = uu3;
     
        }else{//use normal frame velocity to determine inflow
          w0_(m,IM1,k,j,(ie+i+1)) = fmax(0.0, w0_(m,IM1,k,j,ie));
          w0_(m,IM2,k,j,(ie+i+1)) = w0_(m,IM2,k,j,ie);
          w0_(m,IM3,k,j,(ie+i+1)) = w0_(m,IM3,k,j,ie);
	  
        }//close use normal frame vel

	if (nvars > nvars_hyd_mhd)
	  w0_(m,nvars-1,k,j,(ie+i+1)) = w0_(m, nvars-1,k,j,ie);
	
      }//close non-injection cells
    }//close outer x1 boundary
  });//close par for

  //debug print
  if (tde_.inj_cell_debug == 1) {  
    auto inj_host = Kokkos::create_mirror_view_and_copy(HostMemSpace(), inj_cells);
    auto cnt_host = Kokkos::create_mirror_view_and_copy(HostMemSpace(), counter);
    int n_inj = cnt_host();
    for (int ii = 0; ii < n_inj; ii++) {
      std::cout << "inj: x1=" << inj_host(ii,0) << " x2=" << inj_host(ii,1)
                << " x3=" << inj_host(ii,2) << " dr=" << inj_host(ii,3)
                << " dens=" << inj_host(ii,4) << "\n";
    }
  }//debug print block

  //MR: should we set the intensities in the injection cells with Tstream? For other cells, zero-out inflowing I?
  if (is_radiation_enabled) { 
    // Set X1-BCs on i0 if Meshblock face is at the edge of computational domain
    par_for("outflow_rad_x1", DevExeSpace(),0,(nmb-1),0,nang1,0,(n3-1),0,(n2-1),
    KOKKOS_LAMBDA(int m, int n, int k, int j) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user) {
        for (int i=0; i<ng; ++i) {
          i0_(m,n,k,j,is-i-1) = i0_(m,n,k,j,is);
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
        for (int i=0; i<ng; ++i) {
          i0_(m,n,k,j,ie+i+1) = i0_(m,n,k,j,ie);
        }
      }
    });
  }

  
  // PrimToCons on X1 physical boundary ghost zones
  pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,is-ng,is-1,0,(n2-1),0,(n3-1));
  pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,ie+1,ie+ng,0,(n2-1),0,(n3-1));

  pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),js-ng,js,0,(n3-1));
  pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),je,je+ng,0,(n3-1));

  par_for("fixed_x2", DevExeSpace(),0,(nmb-1),0,(n3-1),0,(ng-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // inner x2 boundary
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX((js-j-1)-js, indcs.nx2, x2min, x2max); //-1,-2 are ghost zones

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    //Real rho, pgas, uu1, uu2, uu3;
    if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
      //ComputePrimitiveSingle(x1v,x2v,x3v,coord,bondi_,rho,pgas,uu1,uu2,uu3);
      w0_(m,IDN,k,js-j-1,i) = w0_(m,IDN,k,js,i);
      w0_(m,IEN,k,js-j-1,i) = w0_(m,IEN,k,js,i);

      if (tde_.bc_4vel){ //use 4-velocity to determine inflow
        Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x1v, x2v, x3v, coord.is_minkowski, coord.bh_spin,
          glower, gupper);
        Real uu1 = w0_(m,IM1,k,js,i);
        Real uu2 = w0_(m,IM2,k,js,i);
        Real uu3 = w0_(m,IM3,k,js,i);
        Real q = glower[1][1]*uu1*uu1 +2.0*glower[1][2]*uu1*uu2 +2.0*glower[1][3]*uu1*uu3
                 + glower[2][2]*uu2*uu2 +2.0*glower[2][3]*uu2*uu3
                 + glower[3][3]*uu3*uu3;
        Real alpha = sqrt(-1.0/gupper[0][0]);
        Real gamma = sqrt(1.0 + q);
        Real u0 = gamma / alpha;
        Real u1 = uu1 + gupper[0][1]/gupper[0][0] * u0;
        Real u2 = uu2 + gupper[0][2]/gupper[0][0] * u0;
        Real u3 = uu3 + gupper[0][3]/gupper[0][0] * u0;

        if (u2 > 0.0){ // inflow at inner x2
            Real u2new = 0.0;
            Real tmp = glower[1][1]*u1*u1 + 2.0*glower[1][2]*u1*u2new + 2.0*glower[1][3]*u1*u3
                     + glower[2][2]*u2new*u2new + 2.0*glower[2][3]*u2new*u3
                     + glower[3][3]*u3*u3;
            Real gammasq = 1.0 + tmp;
            Real b = glower[0][1]*u1 + glower[0][2]*u2new + glower[0][3]*u3;
            Real u0new = (-b - sqrt(fmax(SQR(b) - glower[0][0]*gammasq, 0.0)))/glower[0][0];

            uu1 = u1    - gupper[0][1]/gupper[0][0] * u0new;
            uu2 = u2new - gupper[0][2]/gupper[0][0] * u0new;
            uu3 = u3    - gupper[0][3]/gupper[0][0] * u0new;
        }
        w0_(m,IM1,k,js-j-1,i) = uu1;
        w0_(m,IM2,k,js-j-1,i) = uu2;
        w0_(m,IM3,k,js-j-1,i) = uu3;

      }else{//use normal frame velocity to determine inflow
        w0_(m,IM1,k,js-j-1,i) = w0_(m,IM1,k,js,i);
        w0_(m,IM2,k,js-j-1,i) = fmin(0.0, w0_(m,IM2,k,js,i));
        w0_(m,IM3,k,js-j-1,i) = w0_(m,IM3,k,js,i);
      }
    }//close inner x2 boundary

    // outer x2 boundary
    x2v = CellCenterX((je+j+1)-js, indcs.nx2, x2min, x2max);

    if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
      
      w0_(m,IDN,k,(je+j+1),i) = w0_(m,IDN,k,je,i);
      w0_(m,IEN,k,(je+j+1),i) = w0_(m,IEN,k,je,i);
      if (tde_.bc_4vel){ //use 4-velocity to determine inflow
        Real glower[4][4], gupper[4][4];
        ComputeMetricAndInverse(x1v, x2v, x3v, coord.is_minkowski, coord.bh_spin,
          glower, gupper);
        Real uu1 = w0_(m,IM1,k,je,i);
        Real uu2 = w0_(m,IM2,k,je,i);
        Real uu3 = w0_(m,IM3,k,je,i);
        Real q = glower[1][1]*uu1*uu1 +2.0*glower[1][2]*uu1*uu2 +2.0*glower[1][3]*uu1*uu3
                 + glower[2][2]*uu2*uu2 +2.0*glower[2][3]*uu2*uu3
                 + glower[3][3]*uu3*uu3;
        Real alpha = sqrt(-1.0/gupper[0][0]);
        Real gamma = sqrt(1.0 + q);
        Real u0 = gamma / alpha;
        Real u1 = uu1 + gupper[0][1]/gupper[0][0] * u0;
        Real u2 = uu2 + gupper[0][2]/gupper[0][0] * u0;
        Real u3 = uu3 + gupper[0][3]/gupper[0][0] * u0;

        if (u2 < 0.0){ // inflow at outer x2
            Real u2new = 0.0;
            Real tmp = glower[1][1]*u1*u1 + 2.0*glower[1][2]*u1*u2new + 2.0*glower[1][3]*u1*u3
                     + glower[2][2]*u2new*u2new + 2.0*glower[2][3]*u2new*u3
                     + glower[3][3]*u3*u3;
            Real gammasq = 1.0 + tmp;
            Real b = glower[0][1]*u1 + glower[0][2]*u2new + glower[0][3]*u3;
            Real u0new = (-b - sqrt(fmax(SQR(b) - glower[0][0]*gammasq, 0.0)))/glower[0][0];

            uu1 = u1    - gupper[0][1]/gupper[0][0] * u0new;
            uu2 = u2new - gupper[0][2]/gupper[0][0] * u0new;
            uu3 = u3    - gupper[0][3]/gupper[0][0] * u0new;
        }
        w0_(m,IM1,k,je+j+1,i) = uu1;
        w0_(m,IM2,k,je+j+1,i) = uu2;
        w0_(m,IM3,k,je+j+1,i) = uu3;

      }else{//use normal frame velocity to determine inflow
          w0_(m,IM1,k,(je+j+1),i) = w0_(m,IM1,k,je,i);
          w0_(m,IM2,k,(je+j+1),i) = fmax(0.0, w0_(m,IM2,k,je,i));
          w0_(m,IM3,k,(je+j+1),i) = w0_(m,IM3,k,je,i);
      }
    }//close outer x2 boundary
  });//close par for 

  if (is_radiation_enabled) {
    // Set X2-BCs on i0 if Meshblock face is at the edge of computational domain
    par_for("outflow_rad_x2", DevExeSpace(),0,(nmb-1),0,nang1,0,(n3-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int n, int k, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x2) == BoundaryFlag::user) {
        for (int j=0; j<ng; ++j) {
          i0_(m,n,k,js-j-1,i) = i0_(m,n,k,js,i);
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x2) == BoundaryFlag::user) {
        for (int j=0; j<ng; ++j) {
          i0_(m,n,k,je+j+1,i) = i0_(m,n,k,je,i);
        }
      }
    });
  }//radiation

  pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),js-ng,js-1,0,(n3-1));
  pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),je+1,je+ng,0,(n3-1));

  pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),0,(n2-1),ks-ng,ks);
  pm->pmb_pack->phydro->peos->ConsToPrim(u0_,w0_,false,0,(n1-1),0,(n2-1),ke,ke+ng);
  par_for("fixed_ix3", DevExeSpace(),0,(nmb-1),0,(ng-1),0,(n2-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // inner x3 boundary
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX((ks-k-1)-ks, indcs.nx3, x3min, x3max);

    //Real rho, pgas, uu1, uu2, uu3;
    if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
      //ComputePrimitiveSingle(x1v,x2v,x3v,coord,bondi_,rho,pgas,uu1,uu2,uu3);
      w0_(m,IDN,ks-k-1,j,i) = w0_(m,IDN,ks,j,i);
      w0_(m,IEN,ks-k-1,j,i) = w0_(m,IEN,ks,j,i);

      if (tde_.bc_4vel){ //use 4-velocity to determine inflow
        Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x1v, x2v, x3v, coord.is_minkowski, coord.bh_spin,
          glower, gupper);
        Real uu1 = w0_(m,IM1,ks,j,i);
        Real uu2 = w0_(m,IM2,ks,j,i);
        Real uu3 = w0_(m,IM3,ks,j,i);
        Real q = glower[1][1]*uu1*uu1 +2.0*glower[1][2]*uu1*uu2 +2.0*glower[1][3]*uu1*uu3
                 + glower[2][2]*uu2*uu2 +2.0*glower[2][3]*uu2*uu3
                 + glower[3][3]*uu3*uu3;
        Real alpha = sqrt(-1.0/gupper[0][0]);
        Real gamma = sqrt(1.0 + q);
        Real u0 = gamma / alpha;
        Real u1 = uu1 + gupper[0][1]/gupper[0][0] * u0;
        Real u2 = uu2 + gupper[0][2]/gupper[0][0] * u0;
        Real u3 = uu3 + gupper[0][3]/gupper[0][0] * u0;

        if (u3 > 0.0){ // inflow at inner x3
            Real u3new = 0.0;
            Real tmp = glower[1][1]*u1*u1 + 2.0*glower[1][2]*u1*u2 + 2.0*glower[1][3]*u1*u3new
                     + glower[2][2]*u2*u2 + 2.0*glower[2][3]*u2*u3new
                     + glower[3][3]*u3new*u3new;
            Real gammasq = 1.0 + tmp;
            Real b = glower[0][1]*u1 + glower[0][2]*u2 + glower[0][3]*u3new;
            Real u0new = (-b - sqrt(fmax(SQR(b) - glower[0][0]*gammasq, 0.0)))/glower[0][0];

            uu1 = u1    - gupper[0][1]/gupper[0][0] * u0new;
            uu2 = u2    - gupper[0][2]/gupper[0][0] * u0new;
            uu3 = u3new - gupper[0][3]/gupper[0][0] * u0new;
        }
        w0_(m,IM1,ks-k-1,j,i) = uu1;
        w0_(m,IM2,ks-k-1,j,i) = uu2;
        w0_(m,IM3,ks-k-1,j,i) = uu3;
      }else{ //use normal frame velocity to determine inflow
          w0_(m,IM1,ks-k-1,j,i) = w0_(m,IM1,ks,j,i);
          w0_(m,IM2,ks-k-1,j,i) = w0_(m,IM2,ks,j,i);
          w0_(m,IM3,ks-k-1,j,i) = fmin(0.0, w0_(m,IM3,ks,j,i));
      }
    }//close inner x3

    // outer x3 boundary
    x3v = CellCenterX((ke+k+1)-ks, indcs.nx3, x3min, x3max); 

    if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
      //ComputePrimitiveSingle(x1v,x2v,x3v,coord,bondi_,rho,pgas,uu1,uu2,uu3);
      w0_(m,IDN,(ke+k+1),j,i) = w0_(m,IDN,ke,j,i);
      w0_(m,IEN,(ke+k+1),j,i) = w0_(m,IEN,ke,j,i);

      if (tde_.bc_4vel){ //use 4-velocity to determine inflow
        Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x1v, x2v, x3v, coord.is_minkowski, coord.bh_spin,
          glower, gupper);
        Real uu1 = w0_(m,IM1,ke,j,i);
        Real uu2 = w0_(m,IM2,ke,j,i);
        Real uu3 = w0_(m,IM3,ke,j,i);
        Real q = glower[1][1]*uu1*uu1 +2.0*glower[1][2]*uu1*uu2 +2.0*glower[1][3]*uu1*uu3
                 + glower[2][2]*uu2*uu2 +2.0*glower[2][3]*uu2*uu3
                 + glower[3][3]*uu3*uu3;
        Real alpha = sqrt(-1.0/gupper[0][0]);
        Real gamma = sqrt(1.0 + q);
        Real u0 = gamma / alpha;
        Real u1 = uu1 + gupper[0][1]/gupper[0][0] * u0;
        Real u2 = uu2 + gupper[0][2]/gupper[0][0] * u0;
        Real u3 = uu3 + gupper[0][3]/gupper[0][0] * u0;

        if (u3 < 0.0){ // inflow at outer x3
          Real u3new = 0.0;
          Real tmp = glower[1][1]*u1*u1 + 2.0*glower[1][2]*u1*u2 + 2.0*glower[1][3]*u1*u3new
                   + glower[2][2]*u2*u2 + 2.0*glower[2][3]*u2*u3new
                   + glower[3][3]*u3new*u3new;
          Real gammasq = 1.0 + tmp;
          Real b = glower[0][1]*u1 + glower[0][2]*u2 + glower[0][3]*u3new;
          Real u0new = (-b - sqrt(fmax(SQR(b) - glower[0][0]*gammasq, 0.0)))/glower[0][0];

          uu1 = u1    - gupper[0][1]/gupper[0][0] * u0new;
          uu2 = u2    - gupper[0][2]/gupper[0][0] * u0new;
          uu3 = u3new - gupper[0][3]/gupper[0][0] * u0new;
        }
        w0_(m,IM1,ke+k+1,j,i) = uu1;
        w0_(m,IM2,ke+k+1,j,i) = uu2;
        w0_(m,IM3,ke+k+1,j,i) = uu3;

      }else{
          w0_(m,IM1,(ke+k+1),j,i) = w0_(m,IM1,ke,j,i);
          w0_(m,IM2,(ke+k+1),j,i) = w0_(m,IM2,ke,j,i);
          w0_(m,IM3,(ke+k+1),j,i) = fmax(0.0, w0_(m,IM3,ke,j,i));
      }
    }//close outer x3
  });//close par for

  if (is_radiation_enabled) {
    // Set X3-BCs on i0 if Meshblock face is at the edge of computational domain
    par_for("outflow_rad_x3", DevExeSpace(),0,(nmb-1),0,nang1,0,(n2-1),0,(n1-1),
    KOKKOS_LAMBDA(int m, int n, int j, int i) {
      if (mb_bcs.d_view(m,BoundaryFace::inner_x3) == BoundaryFlag::user) {
        for (int k=0; k<ng; ++k) {
          i0_(m,n,ks-k-1,j,i) = i0_(m,n,ks,j,i);
        }
      }
      if (mb_bcs.d_view(m,BoundaryFace::outer_x3) == BoundaryFlag::user) {
        for (int k=0; k<ng; ++k) {
          i0_(m,n,ke+k+1,j,i) = i0_(m,n,ke,j,i);
        }
      }
    });
  }

  pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),0,(n2-1),ks-ng,ks-1);
  pm->pmb_pack->phydro->peos->PrimToCons(w0_,u0_,0,(n1-1),0,(n2-1),ke+1,ke+ng);

  return;
}


//----------------------------------------------------------------------------------------
// Function for computing accretion fluxes through constant spherical KS radius surfaces, from gr_torus pgen

void TDEFluxes(HistoryData *pdata, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;

  // extract BH parameters
  bool &flat = pmbp->pcoord->coord_data.is_minkowski;
  Real &spin = pmbp->pcoord->coord_data.bh_spin;

  // set nvars, adiabatic index, primitive array w0, and field array bcc0 if is_mhd
  int nvars; Real gamma; bool is_mhd = false;
  DvceArray5D<Real> w0_, bcc0_;
  //debug
  DvceArray5D<Real> u0_;
  if (pmbp->phydro != nullptr) {
    nvars = pmbp->phydro->nhydro + pmbp->phydro->nscalars;
    gamma = pmbp->phydro->peos->eos_data.gamma;
    w0_ = pmbp->phydro->w0;
    u0_ = pmbp->phydro->u0;
  } else if (pmbp->pmhd != nullptr) {
    is_mhd = true;
    nvars = pmbp->pmhd->nmhd + pmbp->pmhd->nscalars;
    gamma = pmbp->pmhd->peos->eos_data.gamma;
    w0_ = pmbp->pmhd->w0;
    bcc0_ = pmbp->pmhd->bcc0;
    u0_ = pmbp->pmhd->u0;
  }

  // Calculate conversion for P to e if using DynGRMHD.
  Real to_ien = 1.;
  if (pmbp->pdyngr != nullptr) {
    to_ien = 1.0 / (gamma - 1.);
  }//IEN stores pressure instead of internal energy in dynamical GR

  // extract grids, number of radii, number of fluxes, and history appending index
//  auto &grids = pm->pgen->spherical_grids; //this is the vector spehrical grid defined earlier
//  int nradii = grids.size();
  int nradii = 0;  // spherical-grid fluxes disabled (see below)
  int nflux = (is_mhd) ? 4 : 3;

  // set number of and names of history variables for hydro or mhd
  //  (1) mass accretion rate
  //  (2) energy flux
  //  (3) angular momentum flux
  //  (4) magnetic flux (iff MHD)
  // add one more entry for injection mass flux
  // plus two entries for mass fluxes read directly from the face-flux array
  pdata->nhist = nradii*nflux + 3;
  if (pdata->nhist > NHISTORY_VARIABLES) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "User history function specified pdata->nhist larger than"
              << " NHISTORY_VARIABLES" << std::endl;
    exit(EXIT_FAILURE);
  }
//  for (int g=0; g<nradii; ++g) {
//    std::stringstream stream;
//    stream << std::fixed << std::setprecision(1) << grids[g]->radius;
//    std::string rad_str = stream.str();
//    pdata->label[nflux*g+0] = "mdot_" + rad_str;
//    pdata->label[nflux*g+1] = "edot_" + rad_str;
//    pdata->label[nflux*g+2] = "ldot_" + rad_str;
//    if (is_mhd) {
//      pdata->label[nflux*g+3] = "phi_" + rad_str;
//    }
//  }


  // DISABLED: spherical-grid flux measurement (interpolation at fixed radii) is too
  // coarse to resolve the stream and slows down the run; kept for reference.
//  // go through angles at each radii:
//  DualArray2D<Real> interpolated_bcc;  // needed for MHD
//  for (int g=0; g<nradii; ++g) {
//    // zero fluxes at this radius
//    pdata->hdata[nflux*g+0] = 0.0;
//    pdata->hdata[nflux*g+1] = 0.0;
//    pdata->hdata[nflux*g+2] = 0.0;
//    if (is_mhd) pdata->hdata[nflux*g+3] = 0.0;

//    // interpolate primitives (and cell-centered magnetic fields iff mhd)
//    if (is_mhd) {
//      grids[g]->InterpolateToSphere(3, bcc0_);
//      Kokkos::realloc(interpolated_bcc, grids[g]->nangles, 3);
//      Kokkos::deep_copy(interpolated_bcc, grids[g]->interp_vals);
//      interpolated_bcc.template modify<DevExeSpace>();
//      interpolated_bcc.template sync<HostMemSpace>();
//    }
//    // std::cout<<" "<<std::endl;
//    // std::cout<<"in pgen history, calling interpolation: "<<std::endl;
//    grids[g]->InterpolateToSphere(nvars, w0_);

//    // compute fluxes
//    for (int n=0; n<grids[g]->nangles; ++n) {//loop over solid angle domega
//      // extract coordinate data at this angle
//      Real r = grids[g]->radius;
//      Real theta = grids[g]->polar_pos.h_view(n,0);
//      Real phi = grids[g]->polar_pos.h_view(n,1);
//      Real x1 = grids[g]->interp_coord.h_view(n,0);
//      Real x2 = grids[g]->interp_coord.h_view(n,1);
//      Real x3 = grids[g]->interp_coord.h_view(n,2);
//      Real glower[4][4], gupper[4][4];
//      ComputeMetricAndInverse(x1,x2,x3,flat,spin,glower,gupper);

//      // extract interpolated primitives
//      Real &int_dn = grids[g]->interp_vals.h_view(n,IDN);
//      Real &int_vx = grids[g]->interp_vals.h_view(n,IVX);
//      Real &int_vy = grids[g]->interp_vals.h_view(n,IVY);
//      Real &int_vz = grids[g]->interp_vals.h_view(n,IVZ);
//      Real int_ie = grids[g]->interp_vals.h_view(n,IEN)*to_ien;

//      // extract interpolated field components (iff is_mhd)
//      Real int_bx = 0.0, int_by = 0.0, int_bz = 0.0;
//      if (is_mhd) {
//        int_bx = interpolated_bcc.h_view(n,IBX);
//        int_by = interpolated_bcc.h_view(n,IBY);
//        int_bz = interpolated_bcc.h_view(n,IBZ);
//      }

//      // Compute interpolated u^\mu in CKS
//      // convert to full four-velocity
//      Real q = glower[1][1]*int_vx*int_vx + 2.0*glower[1][2]*int_vx*int_vy +
//               2.0*glower[1][3]*int_vx*int_vz + glower[2][2]*int_vy*int_vy +
//               2.0*glower[2][3]*int_vy*int_vz + glower[3][3]*int_vz*int_vz;
//      Real alpha = sqrt(-1.0/gupper[0][0]);
//      Real lor = sqrt(1.0 + q);
//      Real u0 = lor/alpha;
//      Real u1 = int_vx - alpha * lor * gupper[0][1];
//      Real u2 = int_vy - alpha * lor * gupper[0][2];
//      Real u3 = int_vz - alpha * lor * gupper[0][3];

//      // Lower vector indices
//      Real u_0 = glower[0][0]*u0 + glower[0][1]*u1 + glower[0][2]*u2 + glower[0][3]*u3;
//      Real u_1 = glower[1][0]*u0 + glower[1][1]*u1 + glower[1][2]*u2 + glower[1][3]*u3;
//      Real u_2 = glower[2][0]*u0 + glower[2][1]*u1 + glower[2][2]*u2 + glower[2][3]*u3;
//      Real u_3 = glower[3][0]*u0 + glower[3][1]*u1 + glower[3][2]*u2 + glower[3][3]*u3;

//      // Calculate 4-magnetic field (returns zero if not MHD), fluid frame
//      Real b0 = u_1*int_bx + u_2*int_by + u_3*int_bz;
//      Real b1 = (int_bx + b0 * u1) / u0;
//      Real b2 = (int_by + b0 * u2) / u0;
//      Real b3 = (int_bz + b0 * u3) / u0;

//      // compute b_\mu in CKS and b_sq (returns zero if not MHD)
//      Real b_0 = glower[0][0]*b0 + glower[0][1]*b1 + glower[0][2]*b2 + glower[0][3]*b3;
//      Real b_1 = glower[1][0]*b0 + glower[1][1]*b1 + glower[1][2]*b2 + glower[1][3]*b3;
//      Real b_2 = glower[2][0]*b0 + glower[2][1]*b1 + glower[2][2]*b2 + glower[2][3]*b3;
//      Real b_3 = glower[3][0]*b0 + glower[3][1]*b1 + glower[3][2]*b2 + glower[3][3]*b3;
//      Real b_sq = b0*b_0 + b1*b_1 + b2*b_2 + b3*b_3;

//      // Transform CKS 4-velocity and 4-magnetic field to spherical KS
//      Real a2 = SQR(spin);
//      Real rad2 = SQR(x1)+SQR(x2)+SQR(x3);
//      Real r2 = SQR(r);
//      Real sth = sin(theta);
//      Real sph = sin(phi);
//      Real cph = cos(phi);
//      Real drdx = r*x1/(2.0*r2 - rad2 + a2);
//      Real drdy = r*x2/(2.0*r2 - rad2 + a2);
//      Real drdz = (r*x3 + a2*x3/r)/(2.0*r2-rad2+a2);
//      // contravariant r component of 4-velocity
//      Real ur  = drdx *u1 + drdy *u2 + drdz *u3;
//      // contravariant r component of 4-magnetic field (returns zero if not MHD)
//      Real br  = drdx *b1 + drdy *b2 + drdz *b3;
//      // covariant phi component of 4-velocity
//      Real u_ph = (-r*sph-spin*cph)*sth*u_1 + (r*cph-spin*sph)*sth*u_2;
//      // covariant phi component of 4-magnetic field (returns zero if not MHD)
//      Real b_ph = (-r*sph-spin*cph)*sth*b_1 + (r*cph-spin*sph)*sth*b_2;

//      // integration params
//      Real &domega = grids[g]->solid_angles.h_view(n);
//      Real sqrtmdet = (r2+SQR(spin*cos(theta)));

//      // compute area/mass flux
//      pdata->hdata[nflux*g+0] += -1.0*int_dn*ur*sqrtmdet*domega; //Newt: - rho * u_r * r * domega

//      // compute energy flux
//      Real t1_0 = (int_dn + gamma*int_ie + b_sq)*ur*u_0 - br*b_0;
//      pdata->hdata[nflux*g+1] += -1.0*t1_0*sqrtmdet*domega;

//      // compute angular momentum flux
//      Real t1_3 = (int_dn + gamma*int_ie + b_sq)*ur*u_ph - br*b_ph;
//      pdata->hdata[nflux*g+2] += t1_3*sqrtmdet*domega;

//      // compute magnetic flux
//      if (is_mhd) {
//        pdata->hdata[nflux*g+3] += 0.5*fabs(br*u0 - b0*ur)*sqrtmdet*domega;
//      }

//      // //debug, check primitive/conservative
//      // if (g==1 and int_dn>0.0){
//      //  std::cout<<"g="<<g<<", n="<<n<<", r="<<r<<", theta="<<theta<<", phi="<<phi<<", interp_x1="<<x1<<", interp_x2="<<x2<<", interp_x3="<<x3<<", int_dn="<<int_dn<<", int_vx="<<int_vx<<", int_vy="<<int_vy<<", int_vz="<<int_vz<<", ur="<<ur<<", u1="<<u1<<", u2="<<u2<<", u3="<<u3<<std::endl;
//      // }//debug
      
//    }
//  }

  // add boundary injection entry
  pdata->label[nradii*nflux] = "mdot_inj";
  // capture mesh varialbes
  auto &indcs = pm->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  auto &mb_bcs = pmbp->pmb->mb_bcs;
  int &is = indcs.is;  int &ie = indcs.ie;
  int &js = indcs.js;
  int &ks = indcs.ks;
  int ng = indcs.ng;
  int n2 = indcs.nx2 + 2*ng;
  int n3 = indcs.nx3 + 2*ng;
  int nmb = pmbp->nmb_thispack;
  auto tde_ = tde;

  Real mdot_inj = 0.0;
  Kokkos::parallel_reduce("mdot_inj",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0,0,0},{nmb,n3,n2}),
    KOKKOS_LAMBDA(int m, int k, int j, Real &lsum) {
      if (mb_bcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
        Real x1v = CellCenterX((ie+1)-is, indcs.nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        Real x2v = CellCenterX(j-js,      indcs.nx2, size.d_view(m).x2min, size.d_view(m).x2max);
        Real x3v = CellCenterX(k-ks,      indcs.nx3, size.d_view(m).x3min, size.d_view(m).x3max);
        Real dr_now = sqrt(SQR(x1v-tde_.x1_inj)+SQR(x2v-tde_.x2_inj)+SQR(x3v-tde_.x3_inj));
        if (dr_now <= tde_.r_inj_thresh_coarse) {
          Real dx2 = (size.d_view(m).x2max - size.d_view(m).x2min) / indcs.nx2;
          Real dx3 = (size.d_view(m).x3max - size.d_view(m).x3min) / indcs.nx3;
          lsum += tde_.local_dens * fabs(tde_.ux1_inj) * dx2 * dx3; //approximation
        }
      }
    }, mdot_inj);
#ifdef MPI_PARALLEL
  MPI_Allreduce(MPI_IN_PLACE, &mdot_inj, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  pdata->hdata[nradii*nflux] = mdot_inj;

  // Mass fluxes read directly from the hydro face-flux array (no spherical grid, no
  // interpolation). uflx holds the fluxes of the last RK stage of the step just completed
  // (after FOFC and AMR flux correction); history is written before AMR, so uflx matches
  // the current MeshBlocks. Each rank sums its own blocks; history output sums the ranks.
  //  mdot_finj: inflow through outer-x1 faces whose first ghost cell (ie+1) lies
  //             within r_inj_thresh_coarse, i.e. the injection face
  //  mdot_bnet: net inflow through all physical (non-block) boundary faces
  pdata->label[nradii*nflux+1] = "mdot_finj";  // header prints <=10 chars
  pdata->label[nradii*nflux+2] = "mdot_bnet";
  Real mdot_face_inj = 0.0, mdot_bnd_net = 0.0;
  if (pmbp->phydro != nullptr) {
    int &je = indcs.je;  int &ke = indcs.ke;
    auto flx1 = pmbp->phydro->uflx.x1f;
    auto flx2 = pmbp->phydro->uflx.x2f;
    auto flx3 = pmbp->phydro->uflx.x3f;
    const bool multi_d = pm->multi_d, three_d = pm->three_d;
    const int nkj = (ke-ks+1)*(je-js+1);
    const int nki = (ke-ks+1)*(ie-is+1);
    const int nji = (je-js+1)*(ie-is+1);

    // x1 faces: injection face and net inflow through inner/outer x1 boundaries
    Kokkos::parallel_reduce("mdot_face_x1",
    Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkj),
    KOKKOS_LAMBDA(const int idx, Real &s_inj, Real &s_net) {
      int m = idx/nkj;
      int k = (idx - m*nkj)/(je-js+1) + ks;
      int j = (idx - m*nkj)%(je-js+1) + js;
      Real da = size.d_view(m).dx2*size.d_view(m).dx3;
      auto bin = mb_bcs.d_view(m,BoundaryFace::inner_x1);
      auto bout = mb_bcs.d_view(m,BoundaryFace::outer_x1);
      if (bin != BoundaryFlag::block && bin != BoundaryFlag::periodic) {
        s_net += flx1(m,IDN,k,j,is)*da;        // +x flux at inner face = inflow
      }
      if (bout != BoundaryFlag::block && bout != BoundaryFlag::periodic) {
        s_net -= flx1(m,IDN,k,j,ie+1)*da;      // -x flux at outer face = inflow
        if (bout == BoundaryFlag::user) {
          Real x1v = CellCenterX((ie+1)-is, indcs.nx1, size.d_view(m).x1min,
                                 size.d_view(m).x1max);
          Real x2v = CellCenterX(j-js, indcs.nx2, size.d_view(m).x2min,
                                 size.d_view(m).x2max);
          Real x3v = CellCenterX(k-ks, indcs.nx3, size.d_view(m).x3min,
                                 size.d_view(m).x3max);
          Real dr = sqrt(SQR(x1v-tde_.x1_inj) + SQR(x2v-tde_.x2_inj)
                         + SQR(x3v-tde_.x3_inj));
          if (dr <= tde_.r_inj_thresh_coarse) {
            s_inj -= flx1(m,IDN,k,j,ie+1)*da;
          }
        }
      }
    }, Kokkos::Sum<Real>(mdot_face_inj), Kokkos::Sum<Real>(mdot_bnd_net));

    // x2 faces: net inflow through inner/outer x2 boundaries
    if (multi_d) {
      Real s2 = 0.0;
      Kokkos::parallel_reduce("mdot_face_x2",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nki),
      KOKKOS_LAMBDA(const int idx, Real &s_net) {
        int m = idx/nki;
        int k = (idx - m*nki)/(ie-is+1) + ks;
        int i = (idx - m*nki)%(ie-is+1) + is;
        Real da = size.d_view(m).dx1*size.d_view(m).dx3;
        auto bin = mb_bcs.d_view(m,BoundaryFace::inner_x2);
        auto bout = mb_bcs.d_view(m,BoundaryFace::outer_x2);
        if (bin != BoundaryFlag::block && bin != BoundaryFlag::periodic) {
          s_net += flx2(m,IDN,k,js,i)*da;
        }
        if (bout != BoundaryFlag::block && bout != BoundaryFlag::periodic) {
          s_net -= flx2(m,IDN,k,je+1,i)*da;
        }
      }, Kokkos::Sum<Real>(s2));
      mdot_bnd_net += s2;
    }

    // x3 faces: net inflow through inner/outer x3 boundaries
    if (three_d) {
      Real s3 = 0.0;
      Kokkos::parallel_reduce("mdot_face_x3",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nji),
      KOKKOS_LAMBDA(const int idx, Real &s_net) {
        int m = idx/nji;
        int j = (idx - m*nji)/(ie-is+1) + js;
        int i = (idx - m*nji)%(ie-is+1) + is;
        Real da = size.d_view(m).dx1*size.d_view(m).dx2;
        auto bin = mb_bcs.d_view(m,BoundaryFace::inner_x3);
        auto bout = mb_bcs.d_view(m,BoundaryFace::outer_x3);
        if (bin != BoundaryFlag::block && bin != BoundaryFlag::periodic) {
          s_net += flx3(m,IDN,ks,j,i)*da;
        }
        if (bout != BoundaryFlag::block && bout != BoundaryFlag::periodic) {
          s_net -= flx3(m,IDN,ke+1,j,i)*da;
        }
      }, Kokkos::Sum<Real>(s3));
      mdot_bnd_net += s3;
    }
  }
  pdata->hdata[nradii*nflux+1] = mdot_face_inj;
  pdata->hdata[nradii*nflux+2] = mdot_bnd_net;

  // fill rest of the_array with zeros, if nhist < NHISTORY_VARIABLES
  for (int n=pdata->nhist; n<NHISTORY_VARIABLES; ++n) {
    pdata->hdata[n] = 0.0;
  }

  return;
}
//----------------------------------------------------------------------------------------
//! \fn void RefinementCondition()
//! Implements custom AMR refinement condition
void RefinementCondition(MeshBlockPack* pmbp) {
  auto &refine_flag = pmbp->pmesh->pmr->refine_flag;
  int nmb = pmbp->nmb_thispack;
  int mbs = pmbp->pmesh->gids_eachrank[global_variable::my_rank];

  // capture variables for kernels
  auto &indcs = pmbp->pmesh->mb_indcs;
  int &is = indcs.is, nx1 = indcs.nx1;
  int &js = indcs.js, nx2 = indcs.nx2;
  int &ks = indcs.ks, nx3 = indcs.nx3;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  auto &multi_d = pmbp->pmesh->multi_d;
  auto &three_d = pmbp->pmesh->three_d;
  auto &size = pmbp->pmb->mb_size;
  auto &w0 = pmbp->phydro->w0;
  auto &mblev = pmbp->pmb->mb_lev;
  int root_lev = pmbp->pmesh->root_level;

  Real maxdens = tde.amr_maxdens;
  Real mindens = tde.amr_mindens;
  Real maxd2 = tde.amr_maxd2;
  Real mind2 = tde.amr_mind2;
  Real zmax = tde.amr_zmax;
  Real r_mid = tde.amr_r_mid;
  Real r_out = tde.amr_r_out;
  int lvl_in = tde.amrlvl_in;
  int lvl_mid = tde.amrlvl_mid;
  int lvl_out = tde.amrlvl_out;

  par_for_outer("UserProblem_AMR::REFCOND", DevExeSpace(), 0, 0, 0, (nmb - 1),
  KOKKOS_LAMBDA(TeamMember_t tmember, const int m) {
    //max rest-frame density in this meshblock
    Real team_dmax = 0.0;
    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tmember, nkji),
    [=](const int idx, Real& dmax) {
      int k = (idx)/nji;
      int j = (idx - k*nji)/nx1;
      int i = (idx - k*nji - j*nx1) + is;
      j += js;
      k += ks;
      dmax = fmax(w0(m,IDN,k,j,i), dmax);
    },Kokkos::Max<Real>(team_dmax));

    //max normalized second derivative of density in this meshblock
    Real team_d2max = 0.0;
    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(tmember, nkji),
    [=](const int idx, Real& d2max) {
      int k = (idx)/nji;
      int j = (idx - k*nji)/nx1;
      int i = (idx - k*nji - j*nx1) + is;
      j += js;
      k += ks;
      Real d = w0(m,IDN,k,j,i);
      Real d2 = fabs(w0(m,IDN,k,j,i+1) - 2.0*d + w0(m,IDN,k,j,i-1));
      if (multi_d) {d2 += fabs(w0(m,IDN,k,j+1,i) - 2.0*d + w0(m,IDN,k,j-1,i));}
      if (three_d) {d2 += fabs(w0(m,IDN,k+1,j,i) - 2.0*d + w0(m,IDN,k-1,j,i));}
      d2max = fmax((d2/d), d2max);
    },Kokkos::Max<Real>(team_d2max));

    //largest |z| spanned by this meshblock
    Real zblk = fmax(fabs(size.d_view(m).x3min), fabs(size.d_view(m).x3max));

    //minimum radius spanned by this MeshBlock
    Real rx = fmax(0.0, fmax(size.d_view(m).x1min, -size.d_view(m).x1max));
    Real ry = fmax(0.0, fmax(size.d_view(m).x2min, -size.d_view(m).x2max));
    Real rz = fmax(0.0, fmax(size.d_view(m).x3min, -size.d_view(m).x3max));
    Real rmin = sqrt(rx*rx + ry*ry + rz*rz);

    //maximum physical level (0=root grid) allowed in this radial zone
    int cap = (rmin > r_out) ? lvl_out : ((rmin > r_mid) ? lvl_mid : lvl_in);
    int lev = mblev.d_view(m) - root_lev;
    
    //only mark for derefinement when flag has not been set by other criteria
    int &flag = refine_flag.d_view(m+mbs);
    bool ref_dens = (team_dmax > maxdens);
    bool ref_d2 = ((team_d2max > maxd2) && (team_dmax > 2.0*mindens));
    if ((ref_dens || ref_d2) && (zblk < zmax)) {flag = 1;}
    if ((team_dmax < mindens) && (team_d2max < mind2) && (flag == 0)) {flag = -1;}
        
    // radial level cap, applied to flags set by this and any preceding criterion
    if ((flag > 0) && (lev >= cap)) {flag = 0;}
    if (lev > cap) {flag = -1;}
  });

  // sync device array with host
  refine_flag.template modify<DevExeSpace>();
  refine_flag.template sync<HostMemSpace>();
  return;
}

namespace{
//----------------------------------------------------------------------------------------
// Function to interpolate mdot table
// input t_now, mdot_now are in code unit, tables are in c.g.s unit, 
// unit conversion included in this function
void GetMdot(const tde_pgen &tde, Real t_now, Real &mdot_now){

  // table time unit is day
  Real t_now_day = t_now * tde.t_unit / 3600.0 / 24.0;
  Real mdot_now_msunyr = 0.0;

  int n = tde.n_mdot;
  // lower and upper limit
  if (t_now_day <= mdot_t_data[0]){
    mdot_now_msunyr = mdot_data[0];
  }else if(t_now_day >= mdot_t_data[n-1]){
    mdot_now_msunyr = mdot_data[n-1];
  }else{
    // binary search for bracket
    int lo = 0, hi = n - 1;

    while (hi - lo > 1) {
      int mid = (lo + hi) / 2;
      if (mdot_t_data[mid] <= t_now_day){
        lo = mid; 
      }else{ 
        hi = mid;
      }
    }//end while

    Real f = (t_now_day - mdot_t_data[lo]) / (mdot_t_data[hi] - mdot_t_data[lo]);
    // table mdot is in msun/yr
    mdot_now_msunyr = mdot_data[lo] + f * (mdot_data[hi] - mdot_data[lo]);
  } 

  // to code unit, cgs the same as unit.hpp
  Real msun_cgs = 1.98841586e+33;
  Real yr_cgs = 3.15576e+7;
  mdot_now = mdot_now_msunyr * (msun_cgs / yr_cgs) / (tde.m_unit / tde.t_unit);

}

//----------------------------------------------------------------------------------------
// Function for returning corresponding Boyer-Lindquist coordinates of point
// Inputs:
//   x1,x2,x3: global coordinates to be converted
// Outputs:
//   pr,ptheta,pphi: variables pointed to set to Boyer-Lindquist coordinates

KOKKOS_INLINE_FUNCTION
static void GetBoyerLindquistCoordinates(Real spin,
                                         Real x1, Real x2, Real x3,
                                         Real *pr, Real *ptheta, Real *pphi) {
  Real rad = sqrt(SQR(x1) + SQR(x2) + SQR(x3));
  Real r = fmax((sqrt( SQR(rad) - SQR(spin) + sqrt(SQR(SQR(rad)-SQR(spin))
                      + 4.0*SQR(spin)*SQR(x3)) ) / sqrt(2.0)), 1.0);
  *pr = r;
  *ptheta = (fabs(x3/r) < 1.0) ? acos(x3/r) : acos(copysign(1.0, x3));
  *pphi = atan2(r*x2-spin*x1, spin*x2+r*x1) -
          spin*r/(SQR(r)-2.0*r+SQR(spin));
  return;
}

}
