cpplib=cpp/
here=$PWD

cd $cpplib
make Z1

cd $here
mv $cpplib/_Z1.so python/
mv $cpplib/Z1.py python/Z1_backend.py