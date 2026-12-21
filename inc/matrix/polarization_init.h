#pragma once

#include "dg/algorithm.h"

namespace dg {
namespace mat {

/**
 * @brief EXPERIMENTAL polarization solver class for N
 *
 * Try to solve \c N \f$ -\nabla \cdot ( N \nabla \phi) = \rho\f$ for given \c phi and \c rho
 * @attention Converges very slowly if at all
 * @ingroup matrixmatrixoperators
 *
 */
template <class Geometry, class Matrix, class Container>
class PolChargeN
{
    public:
    using geometry_type = Geometry;
    using matrix_type = Matrix;
    using container_type = Container;
    using value_type = get_value_type<Container>;
    ///@brief empty object ( no memory allocation)
    PolChargeN(){}
    /**
     * @brief Construct from Grid
     *
     * @param g The Grid, boundary conditions are taken from here
     * @param dir Direction of the right first derivative in x and y
     *  (i.e. \c dg::forward, \c dg::backward or \c dg::centered),
     * @param jfactor (\f$ = \alpha \f$ ) scale jump terms (1 is a good value but in some cases 0.1 or 0.01 might be better)
     * @note chi is assumed 1 per default
     */
    PolChargeN( const Geometry& g,
        direction dir = forward, value_type jfactor=1.):
        PolChargeN( g, g.bcx(), g.bcy(), dir, jfactor)
    {
    }

    /**
     * @brief Construct from grid and boundary conditions
     * @param g The Grid
     * @param bcx boundary condition in x
     * @param bcy boundary contition in y
     * @param dir Direction of the right first derivative in x and y
     *  (i.e. \c dg::forward, \c dg::backward or \c dg::centered),
     * @param jfactor (\f$ = \alpha \f$ ) scale jump terms (1 is a good value but in some cases 0.1 or 0.01 might be better)
     * @note chi is assumed 1 per default
     */
    PolChargeN( const Geometry& g, bc bcx, bc bcy,
        direction dir = forward,
        value_type jfactor=1.):
        m_gamma(-0.5, {g, bcx, bcy, dir, jfactor})
    {
        m_ell.construct(g, bcx, bcy, dir, jfactor );
        dg::assign(dg::evaluate(dg::zero,g), m_phi);
        dg::assign(dg::evaluate(dg::zero,g), m_dxphi);
        dg::assign(dg::evaluate(dg::zero,g), m_dyphi);
        dg::assign(dg::evaluate(dg::zero,g), m_lapphi);
        dg::assign(dg::evaluate(dg::one,g), m_temp[0]);

        m_temp[2] = m_temp[1] = m_temp[0];
        m_centered[0] = dg::create::dx( g, g.bcx(), dg::centered);
        m_centered[1] = dg::create::dy( g, g.bcy(), dg::centered);
        m_forward[0] = dg::create::dx( g, dg::inverse( g.bcx()), dg::forward);
        m_forward[1] = dg::create::dy( g, dg::inverse( g.bcy()), dg::forward);
        m_backward[0] = dg::create::dx( g, dg::inverse( g.bcx()), dg::backward);
        m_backward[1] = dg::create::dy( g, dg::inverse( g.bcy()), dg::backward);

        dg::assign( dg::create::inv_volume(g),    m_inv_weights);
        dg::assign( dg::create::volume(g),        m_weights);
        dg::assign( dg::create::inv_weights(g),   m_precond);
        m_temp[0]= m_temp[1] = m_temp[2] = m_inv_weights;
        m_chi=g.metric();
        m_sigma = m_vol = dg::tensor::volume(m_chi);
        dg::assign( dg::create::weights(g), m_weights_wo_vol);

        m_advection.construct(g, bcx, bcy);

        //Projections
        Geometry fine_grid = g;
        fine_grid.set( 2*g.n(), g.Nx(), g.Ny());
        m_inter = dg::create::fast_interpolation( g, 2, 1, 1);
        m_project = dg::create::fast_projection( fine_grid, 2, 1, 1);

        m_fine_centered[0] = dg::create::dx( fine_grid, g.bcx(), dg::centered);
        m_fine_centered[1] = dg::create::dy( fine_grid, g.bcy(), dg::centered);
        m_fine_forward[0] = dg::create::dx( fine_grid, dg::inverse( g.bcx()), dg::forward);
        m_fine_forward[1] = dg::create::dy( fine_grid, dg::inverse( g.bcy()), dg::forward);
        m_fine_backward[0] = dg::create::dx( fine_grid, dg::inverse( g.bcx()), dg::backward);
        m_fine_backward[1] = dg::create::dy( fine_grid, dg::inverse( g.bcy()), dg::backward);
        m_fine_phi = dg::evaluate( dg::zero, fine_grid);
        m_fine_x = dg::evaluate( dg::zero, fine_grid);
        m_fine_y = dg::evaluate( dg::zero, fine_grid);
        m_fine_dxphi = dg::evaluate( dg::zero, fine_grid);
        m_fine_dyphi = dg::evaluate( dg::zero, fine_grid);
        m_fine_temp[0] = dg::evaluate( dg::zero, fine_grid);
        m_fine_temp[1] = dg::evaluate( dg::zero, fine_grid);
        m_fine_temp[2] = dg::evaluate( dg::zero, fine_grid);
    }

    ///@copydoc hide_construct
    template<class ...Params>
    void construct( Params&& ...ps)
    {
        //construct and swap
        *this = PolChargeN( std::forward<Params>( ps)...);
    }

    template<class ContainerType0>
    void set_phi( const ContainerType0& phi)
    {
      m_phi = phi;
    }
    /**
     * @brief Return the vector making the matrix symmetric
     *
     * i.e. the volume form
     * @return volume form including weights
     */
    const Container& weights()const {
        return m_ell.weights();
    }
    /**
     * @brief Return the default preconditioner to use in conjugate gradient
     *
     * Currently returns the inverse weights without volume elment divided by the scalar part of \f$ \chi\f$.
     * This is especially good when \f$ \chi\f$ exhibits large amplitudes or variations
     * @return the inverse of \f$\chi\f$.
     */
    const Container& precond()const {
        return m_ell.precond(); //should be -(1. + Delta_\perp \phi)^(-1) but only if 1. + Delta_\perp \phi \neq 0 for all points
    }
    /**
     * @brief Compute reaction-diffusion term and store in output
     *
     * i.e. \f$  y= f(x) = -x - \nabla \cdot (x \nabla_\perp \phi) \f$
     * @param x left-hand-side
     * @param y result
     * @tparam ContainerTypes must be usable with \c Container in \ref dispatch
     */
    template<class ContainerType0, class ContainerType1>
    void operator()( const ContainerType0& x, ContainerType1& y){
        symv( 1., x, 0., y);
    }
    /**
     * @brief Compute reaction-diffusion term and store in output
     *
     * i.e. \f$ y=M(phi) x  \f$
     * @param x left-hand-side
     * @param y result
     * @tparam ContainerTypes must be usable with \c Container in \ref dispatch
     */
    template<class ContainerType0, class ContainerType1>
    void symv( const ContainerType0& x, ContainerType1& y){
        symv( 1., x, 0., y);
    }
    /**
     * @brief Compute reaction-diffusion term and add to output
     *
     * i.e.  \f$ y= alpha*(- 1 - \Delta_\perp \phi - \nabla_\perp \phi \cdot \nabla_\perp ) x +beta*y \f$
     * @param alpha a scalar
     * @param x the ion density term
     * @param beta a scalar
     * @param y result
     * @tparam ContainerTypes must be usable with \c Container in \ref dispatch
     */
    template<class ContainerType0, class ContainerType1>
    void symv( value_type alpha, const ContainerType0& x, value_type beta, ContainerType1& y)
    {
        //non-symmetric (only m_phi and x as input with upwind on -v.Grad N)
//         dg::blas2::symv(1., m_centered[0], m_phi, 0., m_dxphi); //R_x*f
//         dg::blas2::symv(1., m_centered[1], m_phi, 0., m_dyphi); //R_y*f
//         m_advection.upwind( -1.,  m_dxphi, m_dyphi, x, 0., y); // -v.Grad N
//         dg::blas2::symv(m_ell, m_phi, m_temp[2]);
//         dg::blas1::pointwiseDot(m_temp[2], x, m_temp[1]);  //  - N Lap phi
//         dg::blas1::axpby(1., m_temp[1], 1., y); // y =- v. Grad N -  (Lap phi) N
//         dg::blas1::axpby(-1., x, 1.,  y);       // y =- v. Grad N -  (Lap phi) N  - N

        //non.symmetric (only phi and x as input with upwind on div (v N) )
//             dg::blas1::copy( 0., y);
// //          -dx ( n v_x)
//             dg::blas2::symv( 1., m_centered[0], m_phi, 0., m_dxphi); //v_x = d_x phi
//             dg::blas1::pointwiseDot( x, m_dxphi, m_temp[0]);         // f_x = N d_x phi
//             dg::blas2::symv( m_forward[0], m_temp[0], m_temp[1]);
//             dg::blas2::symv( m_backward[0], m_temp[0], m_temp[2]);
//             dg::blas1::evaluate( y, dg::minus_equals(), dg::Upwind(), m_dxphi, m_temp[2], m_temp[1]);
// //          - dy ( n v_y)
//             dg::blas2::symv( 1., m_centered[1], m_phi, 0., m_dyphi); //v_y = d_y phi
//             dg::blas1::pointwiseDot( x, m_dyphi, m_temp[0]); //f_y
//             dg::blas2::symv( m_forward[1], m_temp[0], m_temp[1]);
//             dg::blas2::symv( m_backward[1], m_temp[0], m_temp[2]);
//             dg::blas1::evaluate( y, dg::minus_equals(), dg::Upwind(), m_dyphi, m_temp[2], m_temp[1]);
//
//             dg::blas1::axpby(-1., x, 1.,  y); //- div ( N nabla phi) - N

//             //non.symmetric (only phi and x as input with upwind on div (v N) ) with projections -> should working the best but is worse than projection !
            dg::blas2::symv( m_inter, x, m_fine_x);
            dg::blas2::symv( m_inter, m_phi, m_fine_phi);
            dg::blas1::copy( 0., m_fine_y);
            //-dx ( nv_x)
            dg::blas2::symv( 1., m_fine_centered[0], m_fine_phi, 0., m_fine_dxphi); //v_x
            dg::blas1::pointwiseDot( m_fine_x, m_fine_dxphi, m_fine_temp[0]); //f_x
            dg::blas2::symv( m_fine_forward[0], m_fine_temp[0], m_fine_temp[1]);
            dg::blas2::symv( m_fine_backward[0], m_fine_temp[0], m_fine_temp[2]);
            dg::blas1::evaluate( m_fine_y, dg::minus_equals(), dg::Upwind(), m_fine_dxphi, m_fine_temp[2], m_fine_temp[1]);
            //-dy ( nv_y)
            dg::blas2::symv( 1., m_fine_centered[1], m_fine_phi, 0., m_fine_dyphi); //v_y
            dg::blas1::pointwiseDot( m_fine_x, m_fine_dyphi, m_fine_temp[0]); //f_y
            dg::blas2::symv( m_fine_forward[1], m_fine_temp[0], m_fine_temp[1]);
            dg::blas2::symv( m_fine_backward[1], m_fine_temp[0], m_fine_temp[2]);
            dg::blas1::evaluate( m_fine_y, dg::minus_equals(), dg::Upwind(), m_fine_dyphi, m_fine_temp[2], m_fine_temp[1]);

            //dg::blas1::axpby(-1., m_fine_x, 1.,  m_fine_y); //- div ( N nabla phi) - N
            dg::blas2::symv( m_project, m_fine_y, y);
            dg::blas1::axpby(-1., x, 1.,  y); //which choice: before are after?


         //centered ell disc. -> unstable
//         m_ell.set_chi(x);
//         m_ell.symv(1., m_phi, 0. , y);    //y=- div( N nabla phi)
//         dg::blas1::axpby(-1., x,  1., y);  //y=- div( N nabla phi) - N
    }

    private:
    dg::Elliptic<Geometry,  Matrix, Container> m_ell;
    dg::Helmholtz<Geometry,  Matrix, Container> m_gamma;
    dg::Advection< Geometry, Matrix, Container> m_advection;
    Container m_phi, m_dxphi,m_dyphi, m_lapphi, m_temp[3];
    Container m_fine_x,m_fine_y, m_fine_phi, m_fine_dxphi, m_fine_dyphi, m_fine_lapphi, m_fine_temp[3];

    SparseTensor<Container> m_chi, m_metric;
    Container m_sigma, m_vol;
    Container m_weights, m_inv_weights, m_precond, m_weights_wo_vol;

    Matrix m_centered[2], m_forward[2], m_backward[2];
    Matrix m_fine_forward[2], m_fine_backward[2], m_fine_centered[2];
    dg::MultiMatrix<Matrix, Container> m_inter, m_project;

};

}  //namespace mat

template< class G, class M, class V>
struct TensorTraits< mat::PolChargeN<G, M, V> >
{
    using value_type      = get_value_type<V>;
    using tensor_category = SelfMadeMatrixTag;
};

}  //namespace dg
