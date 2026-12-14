"""Independent four-arm FNO study with optional physical mean-uy projection.

Base architectures copied from the frozen long_study_60h model source on
the factorial redesign; that earlier experiment is not modified or imported at runtime.
Projection is a declared factorial intervention, not full incompressibility,
no-slip wall enforcement, or a pressure-gauge projection.
"""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F

class SpectralConv2d(nn.Module):
    def __init__(self, width: int, modes_x: int, modes_y: int):
        super().__init__()
        self.mx,self.my=modes_x,modes_y
        scale=1./width
        self.positive=nn.Parameter(scale*torch.randn(width,width,modes_x,modes_y,dtype=torch.cfloat))
        self.negative=nn.Parameter(scale*torch.randn(width,width,modes_x,modes_y,dtype=torch.cfloat))
    def forward(self,x):
        n,c,nx,ny=x.shape
        assert self.mx<=nx//2 and self.my<=ny//2+1
        spectrum=torch.fft.rfft2(x,norm='ortho')
        out=spectrum.new_zeros(n,c,nx,ny//2+1)
        out[:,:,:self.mx,:self.my]=torch.einsum('bixy,ioxy->boxy',spectrum[:,:,:self.mx,:self.my],self.positive)
        out[:,:,-self.mx:,:self.my]=torch.einsum('bixy,ioxy->boxy',spectrum[:,:,-self.mx:,:self.my],self.negative)
        return torch.fft.irfft2(out,s=(nx,ny),norm='ortho')

class BaseConditionedFNO(nn.Module):
    def __init__(self,y_coordinates,width=32,modes_x=16,modes_y=8,blocks=4,y_padding=16):
        super().__init__()
        self.width,self.mx,self.my,self.blocks,self.y_padding=width,modes_x,modes_y,blocks,y_padding
        y=torch.as_tensor(y_coordinates,dtype=torch.float32).reshape(1,1,1,-1)
        self.register_buffer('y_coordinate',2*y-1)
        # No x coordinate: retain horizontal translation equivariance.
        self.lift=nn.Conv2d(18,width,1)
        self.spectral=nn.ModuleList([SpectralConv2d(width,modes_x,modes_y) for _ in range(blocks)])
        self.pointwise=nn.ModuleList([nn.Conv2d(width,width,1) for _ in range(blocks)])
        self.project=nn.Sequential(nn.Conv2d(width,2*width,1),nn.GELU(),nn.Conv2d(2*width,4,1))
        # Base residual head starts at persistence; the output may then be projected.
        nn.init.zeros_(self.project[-1].weight);nn.init.zeros_(self.project[-1].bias)
    def forward(self,context,log10_rayleigh):
        assert context.ndim==5 and context.shape[1:3]==(4,4)
        b,_,_,nx,ny=context.shape
        assert self.y_coordinate.shape[-1]==ny
        coordinate=self.y_coordinate.expand(b,1,nx,ny)
        ra=((log10_rayleigh.reshape(b,1,1,1)-8.)/2.).expand(b,1,nx,ny)
        v=self.lift(torch.cat((context.flatten(1,2),coordinate,ra),dim=1))
        # Zero extension reduces direct coupling of the two vertical edges;
        # it does not enforce exact boundary conditions or incompressibility.
        if self.y_padding:v=F.pad(v,(0,self.y_padding,0,0))
        for spectral,pointwise in zip(self.spectral,self.pointwise):
            v=F.gelu(spectral(v)+pointwise(v))
        if self.y_padding:v=v[...,:ny]
        return context[:,-1]+self.project(v)
    def specification(self):
        return {'name':'Rayleigh-conditioned residual FNO','width':self.width,'fourier_modes_x':self.mx,'fourier_modes_y':self.my,
                'spectral_blocks':self.blocks,'y_padding_cells':self.y_padding,'input_history_frames':4,'input_fields':4,
                'coordinate':'exact stored y coordinates, mapped to [-1,1]; no x encoding',
                'conditioning':'(log10(Ra)-8)/2 supplied at every autoregressive step; Pr fixed to 1',
                'boundary_treatment':'periodic x; zero padding/cropping in y; no hard wall/divergence/gauge projection',
                'output':'four normalized field increments added to last context frame',
                'parameter_tensors_numel':sum(p.numel() for p in self.parameters()),
                'real_parameter_degrees_of_freedom':sum(p.numel()*(2 if p.is_complex() else 1) for p in self.parameters())}

def autoregressive(model,context,log10_rayleigh,steps):
    """Self-feeding predictions only. Ground truth is not an input here.
    Gradients through previous predictions remain attached during training.
    """
    outputs=[]
    for _ in range(steps):
        pred=model(context,log10_rayleigh);outputs.append(pred)
        context=torch.cat((context[:,1:],pred[:,None]),dim=1)
    return torch.stack(outputs,dim=1)

def convective_flux(normalized_fields,mean,std):
    physical=normalized_fields*std+mean
    return (physical[...,0,:,:]*physical[...,2,:,:]).mean(dim=(-2,-1))

class MixedBoundaryConv(nn.Module):
    """3x3 convolution: circular along x, replicated padding along y."""
    def __init__(self,cin,cout):
        super().__init__();self.conv=nn.Conv2d(cin,cout,3)
    def forward(self,x):
        return self.conv(F.pad(F.pad(x,(1,1,0,0),mode='replicate'),(0,0,1,1),mode='circular'))

class DoubleConv(nn.Module):
    def __init__(self,cin,cout):
        super().__init__();self.layers=nn.Sequential(MixedBoundaryConv(cin,cout),nn.GELU(),MixedBoundaryConv(cout,cout),nn.GELU())
    def forward(self,x):return self.layers(x)

def periodic_upsample(x,target_shape):
    """Bilinear x interpolation uses circular halo; y uses edge extension.
    Grid sizes are doubled exactly; both full-study grids are divisible by16.
    """
    nx,ny=target_shape
    if (nx,ny)!=(2*x.shape[-2],2*x.shape[-1]):raise ValueError('U-Net expects exact powers-of-two grid hierarchy')
    padded=F.pad(x,(0,0,1,1),mode='circular')
    resized=F.interpolate(padded,scale_factor=2,mode='bilinear',align_corners=False)
    return resized[...,2:-2,:]

class BaseConditionedUNet(nn.Module):
    """Parameter-comparable U-Net; strided pooling is not shift-equivariant
    to arbitrary one-cell horizontal translations. No hard physics projection.
    """
    def __init__(self,y_coordinates,base_width=16,depth=4):
        super().__init__()
        if depth!=4:raise ValueError('This protocol uses four downsampling levels')
        self.base_width,self.depth=base_width,depth
        y=torch.as_tensor(y_coordinates,dtype=torch.float32).reshape(1,1,1,-1)
        self.register_buffer('y_coordinate',2*y-1)
        widths=[base_width*2**i for i in range(depth+1)]
        self.encoder=nn.ModuleList([DoubleConv(18 if i==0 else widths[i-1],widths[i]) for i in range(depth+1)])
        self.decoder=nn.ModuleList([DoubleConv(widths[i+1]+widths[i],widths[i]) for i in range(depth-1,-1,-1)])
        self.output=nn.Conv2d(base_width,4,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,context,log10_rayleigh):
        assert context.ndim==5 and context.shape[1:3]==(4,4)
        b,_,_,nx,ny=context.shape
        if nx%16 or ny%16:raise ValueError('U-Net grid dimensions must be divisible by16')
        coordinate=self.y_coordinate.expand(b,1,nx,ny)
        condition=((log10_rayleigh.reshape(b,1,1,1)-8.)/2.).expand(b,1,nx,ny)
        x=torch.cat((context.flatten(1,2),coordinate,condition),dim=1);skips=[]
        for level,block in enumerate(self.encoder):
            x=block(x)
            if level<self.depth:skips.append(x);x=F.avg_pool2d(x,2)
        for block,skip in zip(self.decoder,reversed(skips)):
            x=periodic_upsample(x,skip.shape[-2:]);x=block(torch.cat((x,skip),dim=1))
        return context[:,-1]+self.output(x)
    def specification(self):
        return {'name':'Rayleigh-conditioned residual U-Net','base_width':self.base_width,'depth':self.depth,
            'encoder_widths':[self.base_width*2**i for i in range(self.depth+1)],'convolution':'two3x3+GELU per block; no batch normalization or dropout',
            'pooling':'2x2 average pooling','upsampling':'bilinear with circular horizontal halo; skip concatenation',
            'coordinate':'exact stored y coordinates; no x encoding','conditioning':'(log10(Ra)-8)/2 supplied at every autoregressive step',
            'boundary_treatment':'circular x convolutions; replicated y padding; no hard wall/divergence/gauge projection',
            'translation_equivariance':'Pooling restricts exact horizontal shift equivariance to multiples of16 grid cells',
            'input_history_frames':4,'input_fields':4,'output':'four normalized increments added to last frame',
            'parameter_tensors_numel':sum(p.numel() for p in self.parameters()),'real_parameter_degrees_of_freedom':sum(p.numel() for p in self.parameters())}

def project_horizontal_mean_uy(normalized_fields, channel_mean, channel_std):
    """Center physical uy over x at every y; preserve b, ux and p bit-for-bit.

    Input/output shape is [..., 4, nx, ny] with channel order b, ux, uy, p.
    This operation is differentiable and uses no learned parameters. No target
    or initial context is modified; the caller applies it to model outputs.
    """
    if normalized_fields.ndim < 3 or normalized_fields.shape[-3] != 4:
        raise ValueError('Expected normalized fields [...,4,nx,ny]')
    mean = torch.as_tensor(channel_mean, device=normalized_fields.device,
                           dtype=normalized_fields.dtype).reshape(4)
    std = torch.as_tensor(channel_std, device=normalized_fields.device,
                          dtype=normalized_fields.dtype).reshape(4)
    uy = normalized_fields[..., 2:3, :, :] * std[2] + mean[2]
    centered_uy = uy - uy.mean(dim=-2, keepdim=True)
    normalized_uy = (centered_uy - mean[2]) / std[2]
    return torch.cat((normalized_fields[..., :2, :, :], normalized_uy,
                      normalized_fields[..., 3:, :, :]), dim=-3)


class _MeanUYProjection:
    """Identical buffers across arms; only the unregistered bool differs."""
    def _initialize_projection(self, channel_mean, channel_std, projection):
        if not isinstance(projection, bool):
            raise TypeError('projection must be a bool')
        if projection and (channel_mean is None or channel_std is None):
            raise ValueError('Physical projection requires training channel mean/std')
        if (channel_mean is None) != (channel_std is None):
            raise ValueError('Provide both channel_mean and channel_std')
        mean = torch.as_tensor([0.] * 4 if channel_mean is None else channel_mean,
                               dtype=torch.float32).reshape(4).clone().detach()
        std = torch.as_tensor([1.] * 4 if channel_std is None else channel_std,
                              dtype=torch.float32).reshape(4).clone().detach()
        if not bool(torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
            raise ValueError('Training normalization must be finite with positive scales')
        self.register_buffer('normalization_mean', mean)
        self.register_buffer('normalization_std', std)
        self.project_mean_uy = projection

    def _apply_output_projection(self, prediction):
        if not self.project_mean_uy:
            return prediction
        return project_horizontal_mean_uy(prediction, self.normalization_mean,
                                           self.normalization_std)

    def _projection_specification(self, spec):
        spec = dict(spec)
        spec.update({
            'project_mean_uy': self.project_mean_uy,
            'projection': ('physical uy <- uy - mean_x(uy) at every y after every full model output, before loss and autoregressive feedback'
                           if self.project_mean_uy else 'disabled'),
            'projection_trainable_parameters': 0,
            'projection_scope': 'horizontal mean vertical velocity only; not full divergence, no-slip, buoyancy-wall, or pressure-gauge enforcement',
            'projection_normalization_mean': self.normalization_mean.detach().cpu().tolist(),
            'projection_normalization_std': self.normalization_std.detach().cpu().tolist(),
            'initial_output': ('projected persistence' if self.project_mean_uy else 'persistence'),
        })
        return spec


class ConditionedFNO(_MeanUYProjection, BaseConditionedFNO):
    def __init__(self, *args, channel_mean=None, channel_std=None, projection=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._initialize_projection(channel_mean, channel_std, projection)

    def forward(self, context, log10_rayleigh):
        return self._apply_output_projection(super().forward(context, log10_rayleigh))

    def specification(self):
        return self._projection_specification(super().specification())


class ConditionedUNet(_MeanUYProjection, BaseConditionedUNet):
    def __init__(self, *args, channel_mean=None, channel_std=None, projection=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._initialize_projection(channel_mean, channel_std, projection)

    def forward(self, context, log10_rayleigh):
        return self._apply_output_projection(super().forward(context, log10_rayleigh))

    def specification(self):
        return self._projection_specification(super().specification())


def build_conditioned_model(y_coordinates, config, channel_mean=None,
                            channel_std=None, projection=None):
    """Explicit projection overrides config['project_mean_uy']; default False.

    Supply identical training normalization to all arms so full initial state
    dictionaries match. The projection flag is deliberately not a state buffer;
    it must be restored from each run's frozen configuration.
    """
    if projection is None:
        projection = config.get('project_mean_uy', False)
    normalization = dict(channel_mean=channel_mean, channel_std=channel_std,
                         projection=projection)
    architecture = config.get('architecture', 'fno')
    if architecture == 'fno':
        return ConditionedFNO(y_coordinates, config['width'], config['modes_x'],
                              config['modes_y'], config.get('blocks', 4),
                              config['y_padding'], **normalization)
    if architecture == 'unet':
        return ConditionedUNet(y_coordinates, config.get('base_width', 16),
                               config.get('depth', 4), **normalization)
    raise ValueError('Unknown architecture: ' + architecture)
