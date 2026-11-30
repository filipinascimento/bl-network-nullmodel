#!/usr/bin/env python

import sys
import os.path
from os.path import join as PJ
import json
import numpy as np
import igraph as ig
import jgf.igraph
import math



class NumpyEncoder(json.JSONEncoder):
	def default(self, obj):
		if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
			np.int16, np.int32, np.int64, np.uint8,
			np.uint16, np.uint32, np.uint64)):
			ret = int(obj)
		elif isinstance(obj, (np.floating,)):
			ret = float(obj)
		elif isinstance(obj, (np.ndarray,)): 
			ret = obj.tolist()
		else:
			ret = json.JSONEncoder.default(self, obj)

		if isinstance(ret, (float)):
			if math.isnan(ret):
				ret = None

		if isinstance(ret, (bytes, bytearray)):
			ret = ret.decode("utf-8")

		return ret
results = {"errors": [], "warnings": [], "brainlife": [], "datatype_tags": [], "tags": []}

def warning(msg):
	global results
	results['warnings'].append(msg) 
	#results['brainlife'].append({"type": "warning", "msg": msg}) 
	print(msg)

def error(msg):
	global results
	results['errors'].append(msg) 
	#results['brainlife'].append({"type": "error", "msg": msg}) 
	print(msg)

def exitApp():
	global results
	with open("product.json", "w") as fp:
		json.dump(results, fp, cls=NumpyEncoder)
	if len(results["errors"]) > 0:
		sys.exit(1)
	else:
		sys.exit()

def exitAppWithError(msg):
	global results
	results['errors'].append(msg) 
	#results['brainlife'].append({"type": "error", "msg": msg}) 
	print(msg)
	exitApp()



configFilename = "config.json"
argCount = len(sys.argv)
if(argCount > 1):
		configFilename = sys.argv[1]

outputDirectory = "output"
outputFile = PJ(outputDirectory,"network.json.gz")

if(not os.path.exists(outputDirectory)):
		os.makedirs(outputDirectory)

with open(configFilename, "r") as fd:
		config = json.load(fd)


modelMethod = "random"
weightMethod = "ignore"
nullCount = 100
configurationMethod = "simple"

if("method" in config):
	modelMethod = config["method"].lower()

if("weights" in config):
	weightMethod = config["weights"].lower()

if "count" in config and config["count"] is not None:
	try:
		value = float(config["count"])
		if not math.isfinite(value) or value < 1 or value != int(value):
			raise ValueError()
		nullCount = int(value)
	except (ValueError, TypeError, OverflowError):
		exitAppWithError("count must be a positive integer.")

if("configuration-method" in config):
	configurationMethod = config["configuration-method"].lower()

if modelMethod not in ("random", "barabasi", "configuration"):
	exitAppWithError("model %s is not valid." % modelMethod)
if weightMethod not in ("ignore", "sample", "average"):
	exitAppWithError("weights must be ignore, sample, or average.")
if modelMethod == "configuration" and configurationMethod not in ("simple", "no_multiple", "vl"):
	exitAppWithError("configuration-method must be simple, no_multiple, or vl.")

networks = jgf.igraph.load(config["network"], compressed=True)
if not networks:
	exitAppWithError("No network found in data. Null models require at least one network in the file.")


def barabasi_edges(n, m):
	# Default igraph BA adds up to m distinct connections from each new vertex.
	return m * n - m * (m + 1) // 2


def barabasi_m(n, edges):
	low, high = 0, max(n - 1, 0)
	while low < high:
		mid = (low + high) // 2
		if barabasi_edges(n, mid) < edges:
			low = mid + 1
		else:
			high = mid
	# Keep nonempty inputs nonempty even when a BA realization is necessarily denser.
	prev = max(1, low - 1) if edges else 0
	return min((prev, low), key=lambda m: abs(barabasi_edges(n, m) - edges))


def make_topology(network):
	n, edges, directed = network.vcount(), network.ecount(), network.is_directed()
	if not edges:
		return ig.Graph(n=n, directed=directed)
	if modelMethod == "random":
		return ig.Graph.Erdos_Renyi(n=n, m=edges, directed=directed)
	if modelMethod == "barabasi":
		return ig.Graph.Barabasi(n=n, m=barabasi_m(n, edges), directed=directed)
	if directed:
		out_degree, in_degree = network.outdegree(), network.indegree()
		try:
			return ig.Graph.Degree_Sequence(out_degree, in_degree, method=configurationMethod)
		except ig.InternalError:
			# The pinned igraph 0.7.1 can reject feasible directed sequences.
			# When the input itself supplies a simple realization, start there
			# and randomize with bounded degree-preserving edge swaps instead.
			if configurationMethod != "no_multiple" or not network.is_simple():
				raise
			result = ig.Graph(n=n, edges=network.get_edgelist(), directed=True)
			result.rewire(n=max(10 * edges, 1), mode="simple")
			return result
	return ig.Graph.Degree_Sequence(network.degree(), method=configurationMethod)


outputNetworks = []
for source_index, network in enumerate(networks):
	if modelMethod == "configuration" and configurationMethod == "vl" and network.is_directed():
		exitAppWithError("configuration-method vl requires an undirected network.")
	try:
		for sample_index in range(nullCount):
			gnull = make_topology(network)
			if weightMethod != "ignore" and "weight" in network.edge_attributes():
				weights = network.es["weight"]
				count = gnull.ecount()
				if count == 0:
					gnull.es["weight"] = []
				elif weightMethod == "sample":
					gnull.es["weight"] = np.random.choice(weights, count).tolist()
				else:
					gnull.es["weight"] = [float(np.mean(weights))] * count

			gnull["null-models"] = nullCount
			gnull["null-models-method"] = modelMethod
			gnull["null-models-weightMethod"] = weightMethod
			gnull["null-models-configurationMethod"] = configurationMethod
			gnull["null-models-source-index"] = source_index
			gnull["null-models-sample-index"] = sample_index
			outputNetworks.append(gnull)
	except (ig.InternalError, ValueError, TypeError) as exc:
		exitAppWithError("Cannot generate a null model for input graph %s: %s" % (source_index, exc))

jgf.igraph.save(outputNetworks, outputFile, compressed=True)
exitApp()
