function activate(ARR) {
	
	let shapeARR = shape(ARR);
	let actfunc = function(parr,inputs) {
		if (type == "sigmoid") {
			return sigmoid(dimen(false,inputs[0],parr),scale);
		}
		else if (type == "RELU") {
			return RELU(dimen(false,inputs[0],parr),scale);
		}
		else if (type == "GELU") {
			return GELU(dimen(false,inputs[0],parr),scale);
		}
	}
	return maketensor(shapeARR.length,shapeARR,actfunc,[ARR]);
	
}

function softmax(ARR) {
	
	let shapeARR = shape(ARR);
	shapeARR = shapeARR.slice(0,shapeARR.length-1);
	let smin = function(parr,inputs) {
		let touse = dimen(false,inputs[0],parr);
		let exsum = 0;
		let arrtoreturn = [];
		for (let g = 0; g < touse.length; g++) {
			exsum += pow(2.718281828459045,touse[g]/smtemperature);
		}
		for (let g = 0; g < touse.length; g++) {
			arrtoreturn[g] = pow(2.718281828459045,touse[g]/smtemperature)/exsum;
			if (isNaN(arrtoreturn[g])) {
				arrtoreturn[g] = 1;
			}
		}
		return arrtoreturn;
	}
	
	if (shapeARR.length == 0) {
		return smin([0],[[ARR]]);
	}
	return maketensor(shapeARR.length,shapeARR,smin,[ARR]);
	
}

function Bsort(ARR,sourceARR,softmaxb,highlow,byprop,prop) {
	
	if (softmaxb == true) {
		ARR = softmax(ARR);
	}
	
	let sorted = [];
	if (byprop != true) {
		sorted = transpose([sourceARR,ARR]);
	}
	else {
		sorted = ARR;
	}
	
	let arrp = 1;
	if (byprop == true) {
		arrp = prop;
	}
	if (highlow == true) {
		sorted.sort(function(p, q) {
			return q[arrp] - p[arrp];
		});
	}
	else {
		sorted.sort(function(p, q) {
			return p[arrp] - q[arrp];
		});
	}

	return sorted;
	
}//[0] is decoded value, [1] is strength of that value

function normalize(ARR,scalar) {
	
	let shapeARR = shape(ARR);
	shapeARR = shapeARR.slice(0,shapeARR.length-1);
	let normin = function(parr,inputs) {
		let touse = dimen(false,inputs[0],parr);
		let arrneg = opxd("mult",CA(touse),tensor(-1,[touse.length]));
		let nv = max(max(touse),max(arrneg))/scalar;//find maximum value
		return opxd("div",CA(touse),tensor(nv,[touse.length]));
	}
	
	if (shapeARR.length == 0) {
		return normin([0],[[ARR]]);
	}
	return maketensor(shapeARR.length,shapeARR,normin,[ARR]);
	
}

function splicef(arr,index,far) {
  
  if (far == undefined) {
    far = 1;
  }
  let frontarr = arr.slice(0,index);
  let backarr = arr.slice(index+far,arr.length);
  return concat(frontarr,backarr);
  
}

function contains(ARR,val) {

	let shapeARR = shape(ARR);
	let conin = function(parr,inputs) {
		if (inputs[1] == false) {
			inputs[1] = (dimen(false,inputs[0],parr)==val);
		}
		return 0;
	}
	let inarr = [ARR,false];
	maketensor(shapeARR.length,shapeARR,conin,inarr);
	return inarr[1];
	
}

function RMSnorm(ARR) {

    let rms = 0;
    for (let a = 0; a < ARR.length; a++) {
        rms += pow(ARR[a],2);
    }
	rms += 0.00001;//epsilon
    rms = Math.sqrt(rms/ARR.length);

    let ra = [];
    for (let a = 0; a < ARR.length; a++) {
        ra[a] = ARR[a]/rms;
    }

    return ra

}

function dotprod(ARR1,ARR2) {

    if (ARR1.length != ARR2.length) {
		print("ERROR:\ninfo:\nARR1:",ARR1,"ARR2:",ARR2)
		exit()
	}
	let dotsum = 0;
	for (let g = 0; g < ARR1.length; g++) {
	    dotsum += ARR1[g]*ARR2[g];
	}
	return dotsum;

}

