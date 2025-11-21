import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np


class Funct2D():
    def __init__(self,func):
        self.xbounds = [-2, 2]
        self.ybounds = [-2, 2]
        self.f = func
        self.samples = 101 # samples along each of x, y axes
        self.epsilon = 0.0001 # epsilon because epsilon-delta definition of limit
        self.error = 0.001 # error for convergence in minsearch
        self.maxiter = 100

    def run(self,x,y):
        return self.f(x,y)

    def gradient(self,x,y):
        """Return a gradient vector (u,v) at some (x,y) in Cartesian form
        Calculation by central difference approximation, governed by self.epsilon"""
        u = (self.f(x+self.epsilon/2,y)-self.f(x-self.epsilon/2,y))/self.epsilon
        v = (self.f(x,y+self.epsilon/2)-self.f(x,y-self.epsilon/2))/self.epsilon
        return u,v

    def hessian(self,x,y):
        """Return a Hessian matrix ((uu, uv),(uv,vv)) at some (x,y)
        Calculation by central difference approximation, governed by self.epsilon"""
        uu = (self.f(x+self.epsilon,y)-2*self.f(x,y)+self.f(x-self.epsilon,y))/self.epsilon**2
        uv = (self.f(x+self.epsilon/2,y+self.epsilon/2)+self.f(x-self.epsilon/2,y-self.epsilon/2)
              -self.f(x-self.epsilon/2,y+self.epsilon/2)-self.f(x+self.epsilon/2,y-self.epsilon/2))/self.epsilon**2
        vv = (self.f(x,y+self.epsilon)-2*self.f(x,y)+self.f(x,y-self.epsilon))/self.epsilon**2
        return ((uu, uv),(uv,vv))

    def show(self):
        plt.show()

    def plot2d(self,showmin=False):
        X = np.linspace(self.xbounds[0],self.xbounds[1],self.samples)
        Y = np.linspace(self.ybounds[0],self.ybounds[1],self.samples)
        Xv, Yv = np.meshgrid(X,Y) 
        f = self.f(Xv,Yv)
        fig, ax = plt.subplots()
        # plot and use colour bar
        cmesh = plt.pcolormesh(X,Y,f,cmap=cm.plasma)
        fig.colorbar(cmesh)
        if showmin:
            self.show_min()
            fig.legend()
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        return fig,ax

    def plot3d(self,showmin=False):
        X = np.linspace(self.xbounds[0],self.xbounds[1],101)
        Y = np.linspace(self.ybounds[0],self.ybounds[1],101)
        Xv, Yv = np.meshgrid(X,Y) 
        f = self.f(Xv,Yv)
        fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
        # plot and use colour bar
        surf = ax.plot_surface(Xv,Yv,f,cmap=cm.plasma,
                               linewidth=0, alpha=0.7, antialiased=False)
        fig.colorbar(surf)
        if showmin:
            self.show_min()
            fig.legend()
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("Rosenbrock") # This label doesn't fit on certain angles
        # rotate the axes for better view
        ax.view_init(azim=75)
        return fig,ax

    def plotcontour(self,showmin=False):
        X = np.linspace(self.xbounds[0],self.xbounds[1],self.samples)
        Y = np.linspace(self.ybounds[0],self.ybounds[1],self.samples)
        Xv, Yv = np.meshgrid(X,Y) 
        f = self.f(Xv,Yv)
        fig, ax = plt.subplots()
        contour = plt.contour(Xv,Yv,f,levels=np.logspace(-0.5,4,15),
                    cmap=cm.plasma, norm="log")
        fig.colorbar(contour)
        if showmin:
            self.show_min()
            fig.legend()
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        return fig,ax

    def show_min(self):
        plt.plot(1,1,"ro",label="global minimum at (1,1)")

    def minsearch(self,searcher,x0,y0):
        """Uses the searcher to find the global minimum numerically from a start point x,y"""
        X = np.zeros(self.maxiter+1)
        Y = np.zeros(self.maxiter+1)
        F = np.zeros(self.maxiter+1)
        X[0],Y[0] = x0,y0
        F[0] = self.f(x0,y0)
        i = 0
        while i < self.maxiter:
            X[i+1],Y[i+1] = searcher.guess(self,X[i],Y[i])
            F[i+1] = self.f(X[i+1],Y[i+1])
            if abs(F[i+1]-F[i]) <= self.error:
                break
            i += 1
        self.pathX,self.pathY,self.pathF = X[:i+1],Y[:i+1],F[:i+1]
        self.iterations = i
        if i >= self.maxiter:
            raise RuntimeWarning(f"Max iterations exceeded. The maximum is {self.maxiter}")
        else:
            return X[i+1],Y[i+1]
        
    def get_minsearch_path(self):
        return self.pathX,self.pathY,self.pathF
            
class Rosenbrock(Funct2D):
    def __init__(self):
        super().__init__(rosenbrock)

    def gradient(self,x,y):
        u = 400*x*(x**2-y)+2*(x-1)
        v = 200*(y-x**2)
        return u,v
    
    def hessian(self,x,y):
        uu = 400*(3*x**2-y)+2
        uv = -400*x
        vv = 200
        return ((uu,uv),(uv,vv))


def rosenbrock(x,y):
    return 100*(y-x**2)**2+(1-x)**2