import numpy as np
import matplotlib.pyplot as plt
from gif import save_gif_PIL
import os
from tqdm import tqdm

Avogadro = 6.02214086e23
Boltzmann = 1.38064852e-23

# potential energy function
def U(x,y,z):
    return 0

# conservative force function
def ConservativeForce(positions, h):
    V = np.vectorize(lambda x:U(*x), signature='(n)->()')
    F = [- (V(positions + i) - V(positions - i)) / (2 * np.linalg.norm(i)) for i in np.diag(h)]
    return np.array(F).T

# total force
def Forces(mass, positions, velocities, gamma, temp, dt):

    natoms, ndims = velocities.shape

    cons = ConservativeForce(positions, np.sqrt(np.mean(velocities**2, axis=0))*dt)
    visc = - gamma * mass * velocities
    noise = np.random.randn(natoms, ndims) * np.sqrt(2 * mass * gamma * Boltzmann * temp / dt)

    return cons + visc + noise

# time evolution
def Evolve(dt, positions, velocities, forces, mass):

    positions += velocities * dt + 0.5 * forces * dt**2 / mass
    velocities += forces * dt / mass

# periodic boundary conditions
def PBC(positions, box):
    for i in range(len(box)):
        positions[:,i] = positions[:,i] - box[i][0]
        positions[:,i] = positions[:,i] - box[i][1] * np.floor(positions[:,i] / box[i][1])
    
    return positions

# main simulation loop
def run(**args):

    natoms, box, dt, temp = args['natoms'], args['box'], args['dt'], args['temp']
    mass, gamma, nsteps   = args['mass'], args['gamma'], args['nsteps']

    dim = len(box)
    positions = np.random.rand(natoms, dim)
    for i in range(dim):
        positions[:,i] = box[i][0] + (box[i][1] -  box[i][0]) * positions[:,i]
    velocities = np.random.randn(natoms, dim)
    mass = mass/Avogadro

    output = []
    os.makedirs('temp', exist_ok=True)
    img_steps = []

    for step in tqdm(range(nsteps), desc='Running simulation'):

        forces = Forces(mass, positions, velocities, gamma, temp, dt)

        Evolve(dt, positions, velocities, forces, mass)

        PBC(positions, box)
        
        inst_temp = np.sum(np.sum((velocities - velocities.mean(axis=0))**2)) * mass / (dim * natoms * Boltzmann)
        output.append(inst_temp)

        if step % 20 == 0:
            plt.xlim(box[0][0], box[0][1])
            plt.ylim(box[1][0], box[1][1])
            plt.title(f'Temp : {inst_temp:.2f} K')
            plt.scatter(positions[:,0], positions[:,1], s=7, c=positions[:,2], cmap='viridis')
            plt.colorbar(label='Z Position')
            plt.axis('off')
            plt.savefig(f'temp/{step}.png')
            plt.close()
            img_steps.append(f'{step}.png')

    return output, img_steps

if __name__ == "__main__":
    parameters = {
        'natoms': 625,                                     #number of atoms in simulation
        'mass': 0.001,                                     #mass of atoms in g
        'temp': 300,                                       #temperature in K
        'gamma': 1e13,                                     #friction coefficient in 1/s
        'dt': 1e-15,                                       #time step in s
        'nsteps': 10000,                                   #number of steps in simulation
        'box': ((0, 1e-8), (0, 1e-8), (0, 1e-8))           #size of the simulation box in m
    }

    output, imgs = run(**parameters)

    plt.plot(np.arange(0,parameters['nsteps']*parameters['dt'], parameters['dt']),output)
    plt.xlabel('Time')
    plt.ylabel('Temperature (K)')
    plt.title('Temperature vs Time')
    plt.show()

    save_gif_PIL('langevin.gif', imgs, 60)
