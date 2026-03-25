# -*- coding: utf-8 -*-
"""
Created on Mon May 12 13:32:39 2025

@author: joseph.stpeter
"""

#%% Analysis Packages
import raster_tools
from raster_tools import Raster, distance, general, Vector, clipping, surface, creation
import numpy as np, geopandas as gpd, pandas as pd, osmnx as ox
import shapely
from rasterio.enums import Resampling
from pathlib import Path
from tqdm import tqdm
import os

#Packages used to get data
import py3dep
import urllib
import requests

#%% Download from REST API
def get_image_service_data(url, ply, out_prefix,res=30,outSR=""):
    '''
    extracts a list of images from a image service given a url, polygon, and output prefix name
 
    url = (string) path to image service e.g., url=r'https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF230/US_230EVT/ImageServer'
    ply = (geoseries or geodataframe) of the study area
    out_prefix = (string) prefix used to save each image
    res = (int) horizontal spatial resolution of raster in meters, default is 30
    '''
    layerInfo=requests.get(url+'?f=pjson')
    dic=layerInfo.json()
    spr=dic['spatialReference']
    m_width=dic['maxImageWidth']
    m_height=dic['maxImageHeight']
    fitem=next(iter(spr))
    ply2=ply.to_crs(spr[fitem])
    xmin,ymin,xmax,ymax=ply2.total_bounds
   
    wcells=int((xmax-xmin)/res)
    hcells=int((ymax-ymin)/res)
   
    if(wcells<m_width):
        m_width=wcells
   
    if(hcells<m_height):
        m_height=hcells
       
   
    wcells_l=np.arange(0,wcells,m_width)
    hcells_l=np.arange(0,hcells,m_height)
   
    xmax2=xmin
    ymax2=ymin
   
    tile=1
 
    rs_lst=[]
    for w in wcells_l:
        for h in hcells_l:
            xmax2 = (m_width*res+xmax2)
            ymax2 = (m_height*res+ymax2)
           
            qry = url+'/exportImage?'
            parm = {
                'f':'json',
                'bbox':','.join([str(xmin),str(ymin),str(xmax2),str(ymax2)]),
                'size':str(m_width) + ',' + str(m_height),
                'imageSR':outSR,
                'format':'tiff'  
            }
            response=requests.get(qry,parm)
            if response.status_code == 200:
                img_url=response.json()['href']
                outname=out_prefix + str(tile) + '.tif'
                urllib.request.urlretrieve(img_url, outname)
                rs_lst.append(Raster(outname))
                tile+=1
               
    return rs_lst
    
#%% Get PODs data
def get_pods(url, geo='',qry='1=1',layer=0):
  '''
  gets a geodataframe from a Feature Service given the url and optionally a bounding geometry and where clause

  url=(string) base url for the feature service
  geo=(object) a bounding box string, shapely polygon, geodataframe, or geoseries. string and shapely polygon objects are assumed to be in the same coordinate system as the feature service
  qry=(string) where clause used to subset the data
  layer= (int) the of the feature service to extract

  return a geodataframe of features
  '''
  s_info=requests.get(url+'?f=pjson').json()
  srn=s_info['spatialReference']['wkid']
  sr='EPSG:'+str(srn)
  if isinstance(geo,gpd.GeoDataFrame):
    geo = (geo.to_crs(sr)).total_bounds
  elif isinstance(geo,gpd.GeoSeries):
    geo = (geo.to_crs(sr)).total_bounds
  elif isinstance(geo,shapely.geometry.Polygon):
    geo = geo.bounds
  else:
    pass
  geo=','.join(np.array(geo).astype(str))
  url1=url+'/'+str(layer)
  l_info=requests.get(url1 + '?f=pjson').json()
  maxrcn=l_info['maxRecordCount']
  if maxrcn>100: maxrcn=100 #used to subset ids so query is not so long
  url2 = url1+'/query?'
  o_info=requests.get(url2,{'where': qry,'geometry':geo,'geometryType': 'esriGeometryEnvelope','returnIdsOnly':'True','f': 'pjson'}).json()
  oid_name=o_info['objectIdFieldName']
  oids=o_info['objectIds']
  numrec=len(oids)
  fslist = []
  for i in range(0, numrec, maxrcn):
    torec = i + (maxrcn-1)
    if torec > numrec:
      torec = numrec

    objectIds = oids[i:torec]
    idstr=oid_name + ' in (' + str(objectIds)[1:-1]+')'
    prm={
        'where': idstr,
        'outFields': '*',
        'returnGeometry': 'true',
        'outSR':srn,
        'f':'pgeojson',
    }
    ftrs=requests.get(url2,prm).json()['features']
    fslist.append(gpd.GeoDataFrame.from_features(ftrs,crs=sr))

  return gpd.pd.concat(fslist)

#%% Defining the fz3 function
from dask import array as da
def fz3(zrs,vrs,stats=["count","sum", "mean", "std",'min','max'],f_name=None):
    if(isinstance(zrs,Vector)):
        zrs=zrs.to_raster(vrs,field=f_name)

    b,x,y=zrs.shape
    cells=x*y
    df_lst=[zrs.data.reshape((cells,1))]
    n_lst=['zone']
    for b in range(vrs.nbands):
        n_lst.append('band_'+str(b+1))
        df_lst.append(vrs.data[b].reshape((cells,1)))

    ds_ar=da.concatenate(df_lst,axis=1)
    df=ds_ar.to_dask_dataframe(columns=n_lst)
    gdf=df.groupby('zone')
    return gdf.agg(stats)

#%% Set variables, NF, or NF list
#NFs = ['Roosevelt National Forest, CO, USA','Arapaho National Forest']
NFs = ['Okanogan-Wenatchee National Forest, WA, USA']
#NFs = ['Tonto National Forest, AZ, USA']
snf=ox.geocode_to_gdf(NFs)
#get boundary buffer from Arc shapefile
sa_file = Path(r"C:\Users\joseph.stpeter\Documents\Data\CWI\CWI_Boundary\Okanogan_Wenatchee_WFL_10mi_buffer.shp") #Path(r"C:\Users\joseph.stpeter\Documents\Data\CFR\AGOL_Maps\WCS_CO_Fireshed.shp") 
if  sa_file.exists():
    sa_gpd = gpd.read_file(sa_file)
    sa_gpd = sa_gpd.to_crs(epsg=4326)
    ply = sa_gpd.geometry
    geo = ply.unary_union
    print("Boundary from file {}".format(sa_file))
else:
    #get the boundary of the NF from OSM
    deg = 0.35
    ply=snf.buffer(deg) 
    geo=snf.unary_union.buffer(deg)
    print("Boundary is buffer of {} degrees".format(deg))
    
#%% Mill location
# Update dictionary of mills as needed, can even implement a search for mills in OSM landuse-industrial, industrial=sawmill
Mills = {"Tonto National Forest, AZ, USA":"6500 E Rte 66, Flagstaff, AZ 86004",
         "Okanogan-Wenatchee National Forest, WA, USA": "4865 OR-35, Hood River, OR 97031",
         "Roosevelt National Forest, CO, USA":"7860 Diagonal Hwy, Longmont, CO",
         "Arapaho National Forest":"7860 Diagonal Hwy, Longmont, CO",
         "Yakama Forest":('46.390489','-120.760813')}

Mill_address = Mills.get(NFs[0]) 

# Check if Mill_address is a tuple
if isinstance(Mill_address, tuple):
    # Assuming the tuple is (latitude, longitude)
    Mill_latlong = pd.DataFrame({'y': [Mill_address[0]], 'x': [Mill_address[1]]})
    sawmill = gpd.GeoDataFrame(Mill_latlong, geometry=gpd.points_from_xy(Mill_latlong['x'], Mill_latlong['y'], crs=4326))
else:
    # If Mill_address is not a tuple, use geocode_to_gdf to get the GeoDataFrame
    sawmill = ox.geocode_to_gdf(Mill_address, which_result=1)

sawmill_pt=sawmill.centroid

#%% Download road and stream data
roads=ox.features_from_polygon(geo,{'highway':['motorway','trunk','primary','secondary','tertiary','unclassified','residential']})
streams=ox.features_from_polygon(geo,{'waterway':['river','stream','canal','ditch']})
wbdy=ox.features_from_polygon(geo,{'water':['lake','reservoir','pond']})

#%% Get DEM from py3dep
dem=py3dep.get_dem(geo,10,4326).expand_dims({'band':1})
dem=Raster(dem)
#dem.save(r'C:\Users\joseph.stpeter\Documents\Data\CFR\CFR_elv.tif')
#%% Download PODs from Rest service
url = r'https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/Nat_PODs_Public/FeatureServer'
pods=get_pods(url,gpd.GeoDataFrame(geometry=[geo],crs=snf.crs),layer=1)#select polygon layer (layer 1, most coverage) and generate boundary of each polygon for analysis
#pods.to_file(r'C:\Users\joseph.stpeter\Documents\Data\CFR\pods\Fireshed_pod_lines', engine='pyogrio')

#%% Clip tree list data and project other datasets to the same projection as the tree list
tlst=Raster(r'C:\Users\joseph.stpeter\Documents\Data\TreeMap_2022\TreeMap_CONUS_2022\TreeMap_CONUS_2022.tif')

ply=ply.to_crs(tlst.crs)
tlst=clipping.clip(clipping.get_vector(ply),tlst)

elv=Raster(dem.xdata.rio.reproject_match(tlst.xdata,Resampling = Resampling.bilinear))
roads=roads.to_crs(tlst.crs).reset_index()
streams=streams.to_crs(tlst.crs).reset_index()
wbdy=wbdy.to_crs(tlst.crs).reset_index()
sawmill=sawmill.to_crs(tlst.crs).centroid
dem=Raster(dem.xdata.rio.reproject_match(tlst.xdata,Resampling = Resampling.bilinear))
pods=pods.to_crs(tlst.crs)

#%% Machine and Travel Rates Tables
#offroad rates of travel
sk_r=2.4 # rubber tire skidder in km/hr
cb_r=3.2 # cable logging in km/hr
hl_r=3.8 # Helicopeter logging in km/hr

#component rates $ per hour or unit area
sk_d=170 # Skidder hourly rate, Arapaho-Roosevelt
cb_d=400 # Cable rate
hl_d=8000 # Helicopter rate
fb_d=31.34 # Feller buncher cost, ccf * 1.2 to dry tonne, Arapaho-Roosevelt
hf_d=56.4 # Hand felling cost, ccf * 1.2 to dry tonne, Arapaho-Roosevelt
pr_d=60.9  # Processing cost per hour (delimbing, cutting to length, chipping and loading) for phaul
lt_d=160 # log truck cost per hour in dollars, Arapaho-Roosevelt
ht_d=3210 # hand treatment, hand thinning and piling, ~$1300/acre *2.471 to hectare, Arapaho-Roosevelt
pf_d=1482.6 # prescribed fire cost, ~$600/acre *2.471 to hectare, Arapaho-Roosevelt

#payloads tonne
sk_p=1.36 # skidder payload in tonne
cb_p=1.13 # cable payload in tonne
hl_p=1.82 # helicopter payload in tonne
lt_p=13.3 # log truck payload in tonne
#%% Step 3: Linking summarized FIA data with tree lists
t_vls,t_cnt=np.unique(tlst,return_counts=True)
tree_tbl=pd.read_csv(r'C:\Users\joseph.stpeter\Documents\Data\TreeMap2022_Tree_Table\TreeMap2022_Tree_Table.csv',sep=',') #C:/Users/joseph.stpeter/Documents/Data/SNF_Notebook_data/TreeMap2016_tree_table.csv
#subset data to values in raster
tree_tbl_sub=tree_tbl[tree_tbl['TM_ID'].isin(t_vls)]#'tm_id'
rspc=pd.read_csv(r'C:\Users\joseph.stpeter\Documents\Data\REF_SPECIES_jen.csv',delimiter=',').dropna()
usp=np.unique(tree_tbl_sub['SPCD'])
rspc=rspc[rspc['SPCD'].isin(usp)]

#Join Biomass equation coefficients with tree table
tree_tbl_sub=tree_tbl_sub.merge(rspc,on='SPCD')

#calculate basal area ft squared per acre (BAA)
tree_tbl_sub['BAA']=(tree_tbl_sub['DBH']**2)*0.005454*tree_tbl_sub['Tree_Count']#DIA TPA_UNADJ

#calculate pounds per acre (AGB)
tree_tbl_sub['AGB']=(np.exp(tree_tbl_sub['JENKINS_TOTAL_B1'] + tree_tbl_sub['JENKINS_TOTAL_B2'] * np.log(tree_tbl_sub['DBH']*2.54))*2.2046)*tree_tbl_sub['Tree_Count']#bone dry pounds per acre #DIA TPA_UNADJ

#calculate stem pounds per acre (SAGB)
tree_tbl_sub['SAGB']=(np.exp(tree_tbl_sub['JENKINS_STEM_WOOD_RATIO_B1'] + tree_tbl_sub['JENKINS_STEM_WOOD_RATIO_B2'] / (tree_tbl_sub['DBH']*2.54)))*tree_tbl_sub['AGB']#bone dry pounds per acre #DIA

#create needle (n) and broad (b) leaf groups (LTYPE)
tree_tbl_sub['LTYPE']=np.where(tree_tbl_sub['SPCD']<300,"n","b")

#create regen vs merch groups
tree_tbl_sub['MTYPE']=np.where(tree_tbl_sub['DBH']<5,'regen','merch') #DIA

#split based on status code (live, dead)
l_tree_tbl_sub = tree_tbl_sub[tree_tbl_sub['STATUSCD']==1] # add back in dead for cost, but separate live for revenue

#summarize by plot and leaf type (LTYPE) and keep BAA TONS
#d = {'BAA':'BAA','TPA_UNADJ':'TPA_UNADJ','AGB':'AGB','SAGB':'SAGB', 'ACTUALHT':'HT'}
l_tree_sum=l_tree_tbl_sub.groupby(['TM_ID','LTYPE','MTYPE']).agg({'BAA':'sum','Tree_Count':'sum','AGB':'sum','SAGB':'sum', 'ACTUALHT':'mean'})#.rename(columns=d) #tm_id TPA_UNADJ
#l_tree_sum=(l_tree_tbl_sub.groupby(['tm_id','LTYPE','MTYPE']).sum()[['BAA','TPA_UNADJ','AGB','SAGB']]
l_tree_sum['ACTUALHT'] = (pd.to_numeric(l_tree_sum['ACTUALHT'], errors='coerce').fillna(0))
#calculate QMD
l_tree_sum['QMD'] = ((l_tree_sum['BAA']/l_tree_sum['Tree_Count'])/0.005454)**0.5

#%%split out baa, tpa, and biomass types
plot_nm=(l_tree_sum[(l_tree_sum.index.get_level_values('MTYPE')=='merch')&(l_tree_sum.index.get_level_values('LTYPE')=='n')]).reset_index(level=[1,2])
plot_bm=(l_tree_sum[(l_tree_sum.index.get_level_values('MTYPE')=='merch')&(l_tree_sum.index.get_level_values('LTYPE')=='b')]).reset_index(level=[1,2])
plot_nr=(l_tree_sum[(l_tree_sum.index.get_level_values('MTYPE')=='regen')&(l_tree_sum.index.get_level_values('LTYPE')=='n')]).reset_index(level=[1,2])
plot_br=(l_tree_sum[(l_tree_sum.index.get_level_values('MTYPE')=='regen')&(l_tree_sum.index.get_level_values('LTYPE')=='b')]).reset_index(level=[1,2])
rm_lst=[plot_nm,plot_bm,plot_nr,plot_br]
at_lst=plot_nm.columns[-6:]

#Reclassify tree list raster to various BAA, TPA, AGB, SAGB, HT and QMD raster surfaces using summarized plot data
rs_lst=[]
for a in at_lst:
    t_lst=[]
    for r in rm_lst:
        rs = tlst.reclassify(r[a].astype('int32').to_dict(),unmapped_to_null=True)
        t_lst.append(rs.where(~rs.to_null_mask(),0)) #set null values to zero and append raster to temp list
    rs_lst.append(general.band_concat(t_lst))

baa,tpa,agb,sagb,ht,qmd=rs_lst #each raster is a 4 band surface with band estimates corresponding to needle leaf merch species, broadleaf  merch species, needle leaf regen species, broad leaf regen species

#%% summarize baa and convert baa (ft sqaured per acre) to bah (m squared per hectare)
bah=general.local_stats(baa,'sum')*0.229568
ttonne=(agb/2000*0.907185)/0.404686*0.09 # 0.09 is specific to tonnes per hectare, agb in lbs, 2000 to tons, 0.9... to tonne, 
stonne=(sagb/2000*0.907185)/0.404686*0.09 # same thing but for stem biomass

#create distance surfaces for pods and water
d_pods=distance.pa_proximity(Vector(pods.boundary).to_raster(dem))
s_rs=Vector(streams).to_raster(dem)
w_rs=Vector(wbdy).to_raster(dem)
d_water=distance.pa_proximity(w_rs.where(~w_rs.to_null_mask(),s_rs))

#%% Slope and aspect raster creation
slp_rs=surface.slope(dem,False) # This slope percent is 0-1, Try different slope calculator here since there seems to be a striping issue with this function
asp_rs=surface.aspect(dem)
slp = slp_rs.eval() #compute so that slope only needs to be calculated once

#%% Speed and raster conversion for road segments
#set speed for road segments
h_speed={'residential':40,'unclassified':24,'tertiary':56,'secondary':72,'primary':88,'trunk':88,'motorway':105}
roads['speed']=roads['highway'].map(h_speed)

roads['maxspeed']=roads['maxspeed'].where(roads['maxspeed']!='signals', 24) #wouldn't just do it, had to add the 'variable = ' not a stable solution
roads['speed'].where(roads['maxspeed'].isna(),roads['maxspeed'].str.slice(0,2).astype(float)) 
roads['conv']=2*(((1/(roads['speed']*1000))*lt_d)/lt_p) #1000 converts kilometers per hour to meters per hour, multiply by log truck cost divided by log truck payload

rds_rs = (Vector(roads).to_raster(elv,'conv').set_null_value(0)).eval() #source surface with all non-road cells (value of zero) set to null

#%% snap sawmill facility to road vertices
sawmill=gpd.GeoDataFrame(geometry = gpd.GeoSeries(sawmill))
smill_b=sawmill.to_crs(dem.crs)
tmp_rds=roads
tmp_rds_seg=tmp_rds.sindex.nearest(smill_b.geometry,return_all=False)[1]
lns=tmp_rds.iloc[tmp_rds_seg].geometry.values
smill_b['cline']=lns
smill_b['npt'] = smill_b.apply(lambda row: row['cline'].interpolate(row['cline'].project(row['geometry'].centroid)), axis=1)#, result_type = 'expand')
saw=Vector(smill_b.set_geometry('npt').set_crs(smill_b.crs))
#%% create barriers to off road skidding
bar2=(d_water>0).set_null_value(0)
# create slope and road distance surfaces
c_rs = creation.constant_raster(elv).set_null_value(0) #constant value of 1 to multiply by distance
#%% convert on road rates and payload into on road cost surface that can be multiplied by the surface distance along a roadway to estimate hauling costs
saw_rs=(saw.to_raster(elv).set_null_value(0)).eval()
on_d_saw = distance.cda_cost_distance(rds_rs,saw_rs,elv)
on_d_saw = on_d_saw.where(on_d_saw >= 0, 0)
# convert onroad surfaces to source surfaces measured in cents / tonne
src_saw = (on_d_saw * 100).astype(int) # on road distance saw by 100 (cents) and then int to surface

# create offroad surface distance surfaces that can be muliplied by rates to estimate dollars per unit
# barriers to motion
b_dst_cs2=bar2#.set_null_value(0) # skidding and cable

#calc distance
saw_d,saw_t,saw_a=distance.cost_distance_analysis(b_dst_cs2,src_saw,elv) # src_saw is cents from transport. saw_d distance from road, saw_a is allocation function, saw_t is which cell other cell moves into (ajoining cell)
saw_d=saw_d.where(saw_d>0,np.nan)
saw_d=saw_d.where(saw_a>0,np.nan)

#%% Onroad, offroad, Felling, processing costs, and Additional Treatments
f1=slp<=0.35 # or 0.35 for slope as percent 0-1
fell=(f1*fb_d).where(f1,hf_d)
prc=creation.constant_raster(elv,pr_d).astype(float)
oc=prc

#Additional treatment costs (per/ha)
#ht_cost=creation.constant_raster(elv,(ht_d*0.09)).astype(float) #0.09ha per cell, removed as duplicate of processing cost
pf_cost=creation.constant_raster(elv,(pf_d*0.09)).astype(float) #0.09ha per cell

#%% Convert offroad rates to a mulitiplier that can be used to calculate dollars per tonne given distance
print("Combining costs...")
s_c= (2 * (((1/(sk_r*1000))*sk_d)/sk_p))    #skidder constant convert distance to dollars per tonne
c_c= (2 * (((1/(cb_r*1000))*cb_d)/cb_p))    #cable constant
h_c= (2 * (((1/(hl_r*1000))*hl_d)/hl_p))    # helicopter constant

# Calculate potential saw costs $/Ton
sk_saw_cost=(saw_d * s_c) + oc
cb_saw_cost=(saw_d * c_c) + oc
hd_saw_cost=(saw_d * h_c) + oc

#%% Operations
rd_dist=distance.cda_cost_distance(c_rs,(rds_rs>0).astype(int),elv)
# Initial conditions 
sk_initial=f1 & (rd_dist<460)
cb=((slp>0.35) & (rd_dist<305))*2 #slope as percent 0-1
# In the transition zone (305-460m), only allow skidder if slope is consistently ≤0.35
transition_zone = (rd_dist >= 305) & (rd_dist < 460)
sk = sk_initial & ~(transition_zone & (slp > 0.35))
skcb=sk+cb
opr=(skcb.where(skcb>0,3) * (rd_dist<915)).astype(float)

#%%Create final rasters
o1=opr==1  # skidder condition
o2=opr==2   # cable condition
o3=opr==3   # helicopter condition
sc1=sk_saw_cost*o1
sc2=cb_saw_cost*o2
sc3=hd_saw_cost*o3

saw_cost=sc1+sc2+sc3 #total cost $/tonne to remove material
add_tr_fr_cost=pf_cost #additional cost to implement prescribed burning and hand treatments this is a constant raster

# Calculate potential haul cost allocated $/Ton
phaul=(saw_a/100)# converts back to cents from integers change
phaul=phaul.where(opr>0,0)
#%% Create desired future condition basal area per hectare
ach=((asp_rs<360) & (asp_rs>290)) | ((asp_rs<70) & (asp_rs>0)) # North and Northwest facing slopes, northeast facing slopes
asp_bah=(ach * 38).where(ach,27.5) # ~ 131 to 100 BAA previous run was ~87 & 60 BAA, transform from boolean to 38 BAH for north facing, 27.5 BAH for not (Go with 30 & 23 for ARP)

#%% SSD Calculation for fuel break width
slope_cat = raster_tools.remap_range(slp, [(-.1,.075,1),(.075,.225,2),(.225,.40,3),(.40,8000,4)], inclusivity='right')

#Low Burn Condition
#For Light (0-10 mph) Windspeed
light_wind_ltcon_delta = raster_tools.remap_range(slope_cat, [(1,2,.8),(2,3,1),(3,4,1),(4,10,2)], inclusivity='left')

#For Moderate (11-20 mph) Windspeed
mod_wind_ltcon_delta = raster_tools.remap_range(slope_cat, [(1,2,1.5),(2,3,2),(3,4,3),(4,10,4)], inclusivity='left')

#For Strong (>20 mph) Windspeed
strong_wind_ltcon_delta = raster_tools.remap_range(slope_cat, [(1,2,2.5),(2,3,3),(3,4,4),(4,10,6)], inclusivity='left')

#Moderate Burn Condition
#For Light (0-10 mph) Windspeed
light_wind_modcon_delta = raster_tools.remap_range(slope_cat, [(1,2,1),(2,3,1),(3,4,1.5),(4,10,2)], inclusivity='left')

#For Moderate (11-20 mph) Windspeed
mod_wind_modcon_delta = raster_tools.remap_range(slope_cat, [(1,2,2),(2,3,2),(3,4,4),(4,10,6)], inclusivity='left')

#For Strong (>20 mph) Windspeed
strong_wind_modcon_delta = raster_tools.remap_range(slope_cat, [(1,2,3),(2,3,3),(3,4,5),(4,10,7)], inclusivity='left')

#Extreme Burn Condition
#For Light (0-10 mph) Windspeed
light_wind_excon_delta = raster_tools.remap_range(slope_cat, [(1,2,1),(2,3,1.5),(3,4,1.5),(4,10,3)], inclusivity='left')

#For Moderate (11-20 mph) Windspeed
mod_wind_excon_delta = raster_tools.remap_range(slope_cat, [(1,2,2),(2,3,2.5),(3,4,5),(4,10,6)], inclusivity='left')

#For Strong (>20 mph) Windspeed
strong_wind_excon_delta = raster_tools.remap_range(slope_cat, [(1,2,3),(2,3,4),(3,4,5),(4,10,10)], inclusivity='left')

#height categories
ht_avg = raster_tools.general.local_stats(ht,'max') #ht.get_bands(1)

#SSD calculation in feet then converted to meters
SSD_lt_lt = (8 * ht_avg * light_wind_ltcon_delta)/3.281 
SSD_mod_lt = (8 * ht_avg * mod_wind_ltcon_delta)/3.281
SSD_strg_lt = (8 * ht_avg * strong_wind_ltcon_delta)/3.281
SSD_lt_mod = (8 * ht_avg * light_wind_modcon_delta)/3.281 
SSD_mod_mod = (8 * ht_avg * mod_wind_modcon_delta)/3.281
SSD_strg_mod = (8 * ht_avg * strong_wind_modcon_delta)/3.281
SSD_lt_ex = (8 * ht_avg * light_wind_excon_delta)/3.281 
SSD_mod_ex = (8 * ht_avg * mod_wind_excon_delta)/3.281
SSD_strg_ex = (8 * ht_avg * strong_wind_excon_delta)/3.281

SSD_ls = [SSD_lt_lt,SSD_mod_lt,SSD_strg_lt,SSD_lt_mod,SSD_mod_mod,SSD_strg_mod,SSD_lt_ex,SSD_mod_ex,SSD_strg_ex]
SSD_names = ['SSD_lt_lt', 'SSD_mod_lt', 'SSD_strg_lt','SSD_lt_mod', 'SSD_mod_mod', 'SSD_strg_mod','SSD_lt_ex', 'SSD_mod_ex', 'SSD_strg_ex']

#%% Bounds to fuel break SSD for desired future BA condition
base_output_dir = r"C:\Users\joseph.stpeter\Documents\Data\CWI\Outputs_2"
Fuel_break_target=[23,18.37,13.78] #15 BAH is 65.34 BAA, 11.5 BAH is 50.094 BAA, 6.89 BAH is 30.01284 BAA, 23 BAH is 100.188 BAA, 18.37 BAH is 80 BAA, 13.78 BAH is 60 BAA

p_bah_dict = {}
SSD_masks = []

for ras, ras_name in zip(SSD_ls, SSD_names):
    SSD_limits = raster_tools.remap_range(ras, [(0, 10, 10)], inclusivity='left')
    ssd_dist = SSD_limits > d_pods
    ssd_dist = ssd_dist.astype(np.float32)
    smt_SSD = raster_tools.focal.focal(ssd_dist, 'mode', 3, 3)
    smt_SSD = smt_SSD.astype(np.int8)
    SSD_masks.append(smt_SSD)
    #smt_SSD.save(os.path.join(base_output_dir, f"{ras_name}.tif"))#Comment out later
    for tar in Fuel_break_target:
        output_name = f"{ras_name}_{tar}_BA"
        p_bah = (smt_SSD * tar).where(smt_SSD, asp_bah)
        p_bah_dict[output_name] = p_bah
    
#%% Giant for loop of final and intermediate outputs for all scenarios 
# Desired Future condition final settings and removal amounts
summary_data = [] # list for summary results
counter = 0 # counter for masking
for name, p_bah in tqdm(list(p_bah_dict.items()), desc="Processing scenarios"):
    t1=p_bah.where((slp_rs<.50),bah) # P-BAH is total BAH (you can think of it as pine if you want), if slope is less than 0.5 (for 0-1 slope perc) or 50 (for 0-100 slope perc) give it P-BAH
    dfc=t1.where(d_water>30.48,bah) # Streamside Management Zone no mechanical treatments within 30.48 meters
    #calc removals to meet DFC
    rem_rs = bah-dfc
    rem_rs = rem_rs.where((rem_rs > 0),0)
    
    #calc % removed BAH and estimate AGB removed to meet DFC (tonne)
    pr_bah=rem_rs/bah
    tonne_rm=general.local_stats(ttonne,'sum') * pr_bah
    stonne_rm=general.local_stats(stonne.get_bands([1,2]),'sum') * pr_bah #only get the merchantable tons
    
    # Mask treatment regions by SSD
    n = len(p_bah_dict.items())//len(SSD_masks)
    ras_len = len(p_bah_dict.items())
    SSD_mask_mapped = [SSD_masks[i // n] for i in range(len(p_bah_dict.items()))]
    tonne_rm_msk = SSD_mask_mapped[counter]*tonne_rm
    counter+=1
    
    # potential treatment units
    rgns=general.regions((tonne_rm_msk>3).astype('int32'),neighbors=4,unique_values=[1]).set_null_value(0) #find unique region change tonne to 3 per cell
    # keep PTU's that fall within a single operating type, with the minimum threshold
    opr_valid = opr.where(rgns > 0, 0)  # Replace nulls with 0 where we have regions
    # Create composite raster using raster operations (stays as Raster)
    composite_raster = (rgns * 10 + opr).where(rgns > 0, 0)

    # Re-run connected component analysis on the composite regions
    # This splits regions where operating type changes
    # Re-run connected component analysis
    split_rgns = general.regions(
        (composite_raster > 0).astype('int32'), 
        neighbors=4, 
        unique_values=[1]
    ).set_null_value(0)

    # Now filter by size as before
    vls, cnts = np.unique(split_rgns.to_numpy(), return_counts=True)# summarize counts by each region, vls, cnts = np.unique(split_rgns_array, return_counts=True)
    df=pd.DataFrame({'regions':vls,'counts':cnts}) #convert to dataframe
    
    # Filter: size > 55 and not background
    r_m_c=df[(df['counts']>55) & (df['regions']>0)] #select regions with counts greater than 55 cells (skip region 0, it is the background)
    
    rdic=r_m_c.reset_index().set_index('regions')['index'].to_dict() #convert to dictionary for remapping
    ptu = split_rgns.reclassify(rdic, True)
    
    #potential cost
    prev=stonne_rm*110#using $55/ton for gate prices and assuming 50% moisture content
    pcost=tonne_rm*fell+add_tr_fr_cost
    phaul_cost=(phaul * stonne_rm) 
    #change file type to 32bit integer, set null value to bottom of negative range. 
    I4_MIN = -2147483648
    
    # Create and format final output rasters
    pcost = pcost.where(pcost >= 0, 0)
    pcost_int = pcost.astype('i4').set_null_value(I4_MIN)
    prev_int = prev.astype('i4').set_null_value(I4_MIN)
    phaul_cost = phaul_cost.where(phaul_cost >= 0, 0)
    phaul_cost_int = phaul_cost.astype('i4').set_null_value(I4_MIN)
    net_profit_ras = prev_int-(pcost_int + phaul_cost)    
    tonne_rm = tonne_rm.where(tonne_rm >= 0, 0)
    tonne_rm_int = tonne_rm.astype('i4').set_null_value(I4_MIN)
    stonne_rm = stonne_rm.where(stonne_rm >= 0, 0)
    stonne_rm_int = stonne_rm.astype('i4').set_null_value(I4_MIN)  
    
    # Compute summarized table 
    stable=fz3(ptu,general.band_concat([pcost_int,prev_int,phaul_cost_int,tonne_rm_int,stonne_rm_int]),['sum']) 
    ztbl=stable.compute().reset_index()
    ztbl=(ztbl[ztbl['zone']>0]).set_index('zone')
    ztbl.columns= ["_".join(a) for a in ztbl.columns.to_flat_index()]
    
    #Convert regions to vector and join data
    v_regions=ptu.to_polygons().compute().set_index('value')
    v_regions=v_regions.merge(ztbl,left_on='value',right_on='zone')
    v_regions['total cost']=v_regions['band_1_sum']+v_regions['band_3_sum']
    v_regions['net profit']=v_regions['band_2_sum']-v_regions['total cost']
    v_regions['hectares']=v_regions.area/10000 #add hectares field
    v_regions['acres']=v_regions['hectares']*2.47105
    v_regions['thincst ph']=v_regions['band_1_sum']/v_regions['hectares']
    v_regions['thincst pa']=v_regions['band_1_sum']/v_regions['acres']
    v_regions['tot costpa']=v_regions['total cost']/v_regions['acres']
    v_regions['revenue pa']=v_regions['band_2_sum']/v_regions['acres']
    v_regions['nprofit pa']=v_regions['net profit']/v_regions['acres']
    v_regions=v_regions.rename(columns={"band_1_sum":"thin cost","band_2_sum":"revenue","band_3_sum":"extrc cost", "band_4_sum":"tonne rm", "band_5_sum":"stonne rm"})
    mean_thin_cost=v_regions['thincst pa'].mean()
    v_regions['cst factor']=v_regions['thincst pa']/mean_thin_cost
    # ▶ Create a subfolder for the scenario
    scenario_folder = os.path.join(base_output_dir, name)
    os.makedirs(scenario_folder, exist_ok=True)

    # ▶ Save outputs into that scenario folder
    dfc.save(os.path.join(scenario_folder, f"dfc_{name}.tif"))
    tonne_rm_int.save(os.path.join(scenario_folder, f"tonne_rm_{name}.tif"))
    stonne_rm_int.save(os.path.join(scenario_folder, f"stonne_rm_{name}.tif"))
    pcost_int.save(os.path.join(scenario_folder, f"thin_cost_{name}.tif"))
    prev_int.save(os.path.join(scenario_folder, f"prev_{name}.tif"))
    phaul_cost.save(os.path.join(scenario_folder, f"extraction_cost_{name}.tif"))
    net_profit_ras.save(os.path.join(scenario_folder, f"net_profit_{name}.tif"))
    v_regions.to_file(os.path.join(scenario_folder, f"CWI_PTU_{name}"), engine='pyogrio') #Change to CFR for CO, CWI for Washington, etc . . . 

    # Save zonal summary table
    v_regions.drop(columns=['geometry']).to_csv(os.path.join(scenario_folder, f"summary_table_{name}.csv"))
    
    # Get totals for overall summary table
    tthin_cost = v_regions['thin cost'].sum()
    ttotal_cost = v_regions['total cost'].sum()
    trev = v_regions['revenue'].sum()
    tnet_profit = v_regions['net profit'].sum()
    tacres = v_regions['acres'].sum()
    tonne_rm_tot = v_regions['tonne rm'].sum()
    stonne_rm_tot = v_regions['stonne rm'].sum()
    med_tcost_pa = v_regions['tot costpa'].median()
    med_thincst_pa = v_regions['thincst pa'].median()
    med_rev_pa = v_regions['revenue pa'].median()
    med_nprof_pa = v_regions['nprofit pa'].median()
    pos_projects = (v_regions['net profit']>=0).sum()
    
    # Get area in cell unit with positive net profit within regions
    net_prof_clp = raster_tools.clipping.clip(v_regions,net_profit_ras)
    positive_count = np.sum((net_prof_clp.values > 0) & ~np.isnan(net_prof_clp.values))
    # Convert cell units 30 m2 to acres - need to make this into a function for other spatial resolutions
    pos_np_acres = (positive_count * 900)/4046.8564224
    
    # Add rows to overall summary table
    row = {'Scenario':name,'Total Thin Cost':tthin_cost,'Total Cost':ttotal_cost, 'Total Revenue':trev, 'Total Net Profit':tnet_profit, 'Total Acres':tacres,'Median Thin Cost pa':med_thincst_pa,'Median Cost pa':med_tcost_pa,'Median Revenue pa':med_rev_pa, 'Median Net Profit pa':med_nprof_pa, 'Pos NP Projects':pos_projects, 'Pos NP acres':pos_np_acres, 'Tonne rm':tonne_rm_tot, 'Stem Tonne rm':stonne_rm_tot}
    summary_data.append(row)
#Finalize summary data and save out
sum_df = pd.DataFrame(summary_data)
sum_df.to_csv(os.path.join(base_output_dir, "summary_table.csv"))